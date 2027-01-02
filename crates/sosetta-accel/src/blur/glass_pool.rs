// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2027 Chenye Jin and UniXNU / Sosetta contributors
extern crate std;

use self::std::{
    io,
    sync::mpsc::{sync_channel, Receiver, SyncSender},
    thread::{self, JoinHandle},
    vec,
    vec::Vec,
};
use super::{glass_rgba8_rows, span, BlurLayout, Rgba8};
use crate::Error;
use core::ops::Range;

// Keep the 512x64 probe on the caller. At least two substantial stripes
// must fit before we start a helper.
const MIN_PIXELS_PER_WORKER: usize = 64 * 1024;

/// Reusable synchronous glass filter for a fixed layout (`std` feature).
///
/// Each worker, including the caller, keeps three horizontal scratch rows.
/// Helpers sleep between frames. Input and output may change on every call.
pub struct GlassPool {
    layout: BlurLayout,
    helpers: Vec<Worker>,
    scratch: Vec<Rgba8>,
}

struct Worker {
    submit: SyncSender<Stripe>,
    done: Receiver<()>,
    thread: JoinHandle<()>,
}

struct Stripe {
    rows: Range<usize>,
    input: *const [Rgba8],
    output: *mut [Rgba8],
}

// SAFETY: Only GlassPool::filter submits stripes. It splits the output into
// exclusive slices, shares only immutable input, and waits for every submitted
// job before either borrow ends, including on unwind.
unsafe impl Send for Stripe {}

impl Worker {
    fn start(layout: BlurLayout) -> io::Result<Self> {
        let (submit, incoming) = sync_channel::<Stripe>(1);
        let (finished, done) = sync_channel(1);
        let mut scratch = vec![[0; 4]; 3 * layout.width];
        let thread = thread::Builder::new().spawn(move || {
            while let Ok(stripe) = incoming.recv() {
                // SAFETY: The pending frame holds these borrows until this
                // worker signals completion. No references escape the call.
                unsafe {
                    glass_rgba8_rows(
                        layout,
                        stripe.rows,
                        &*stripe.input,
                        &mut *stripe.output,
                        &mut scratch,
                    )
                    .expect("validated glass stripe");
                }
                if finished.send(()).is_err() {
                    break;
                }
            }
        })?;
        Ok(Self {
            submit,
            done,
            thread,
        })
    }
}

// A frame may unwind during dispatch or while the caller filters its own
// stripe. Drain the submitted prefix even if another worker has failed.
struct Pending<'a> {
    helpers: &'a [Worker],
    submitted: usize,
}

impl Pending<'_> {
    fn wait(&mut self) -> bool {
        let mut ok = true;
        while self.submitted > 0 {
            self.submitted -= 1;
            ok &= self.helpers[self.submitted].done.recv().is_ok();
        }
        ok
    }
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        self.wait();
    }
}

impl GlassPool {
    /// Build once per layout. `max_workers` includes the calling thread.
    /// A partial startup failure joins all helpers already created.
    pub fn new(layout: BlurLayout, max_workers: usize) -> io::Result<Self> {
        let invalid = || io::Error::from(io::ErrorKind::InvalidInput);
        if max_workers == 0 {
            return Err(invalid());
        }
        let mut pool = Self {
            layout,
            helpers: Vec::new(),
            scratch: Vec::new(),
        };
        let BlurLayout {
            width,
            height,
            input_stride,
            output_stride,
        } = layout;
        if width == 0 || height == 0 {
            return Ok(pool);
        }
        span(width, height, input_stride).map_err(|_| invalid())?;
        span(width, height, output_stride).map_err(|_| invalid())?;
        let rows = width.checked_mul(3).ok_or_else(invalid)?;
        pool.scratch
            .try_reserve_exact(rows)
            .map_err(|_| invalid())?;
        pool.scratch.resize(rows, [0; 4]);
        let min_rows = MIN_PIXELS_PER_WORKER.div_ceil(width);
        let count = max_workers.min(height / min_rows).max(1);
        for _ in 1..count {
            pool.helpers.push(Worker::start(layout)?);
        }
        Ok(pool)
    }

    /// Maximum active workers for this image, including the caller. Each
    /// parallel worker needs at least 65,536 pixels and one complete row.
    pub fn capacity(&self) -> usize {
        self.helpers.len() + 1
    }

    /// Filter one image and return the actual worker count, capped at
    /// [`Self::capacity`]. A request for one always runs on the caller.
    pub fn filter(
        &mut self,
        input: &[Rgba8],
        output: &mut [Rgba8],
        workers: usize,
    ) -> Result<usize, Error> {
        if workers == 0 {
            return Err(Error::InvalidMode);
        }
        let count = workers.min(self.capacity());
        let layout = self.layout;
        if count == 1 {
            super::glass_rgba8(layout, input, output, &mut self.scratch)?;
            return Ok(1);
        }
        if input.len() < span(layout.width, layout.height, layout.input_stride)?
            || output.len() < span(layout.width, layout.height, layout.output_stride)?
        {
            return Err(Error::ShortBuffer);
        }

        let mut pending = Pending {
            helpers: &self.helpers,
            submitted: 0,
        };
        let mut remaining = output;
        let mut first = 0;
        for (index, helper) in self.helpers[..count - 1].iter().enumerate() {
            let rows = layout.height / count + usize::from(index < layout.height % count);
            let (stripe, tail) = remaining.split_at_mut(rows * layout.output_stride);
            helper
                .submit
                .send(Stripe {
                    rows: first..first + rows,
                    input,
                    output: stripe,
                })
                .expect("glass worker stopped");
            pending.submitted += 1;
            remaining = tail;
            first += rows;
        }
        glass_rgba8_rows(
            layout,
            first..layout.height,
            input,
            remaining,
            &mut self.scratch,
        )?;
        assert!(pending.wait(), "glass worker stopped");
        Ok(count)
    }
}

impl Drop for GlassPool {
    fn drop(&mut self) {
        for helper in self.helpers.drain(..) {
            drop(helper.submit);
            let _ = helper.thread.join();
        }
    }
}
