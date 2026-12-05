//! Local buffers - plyphon's ports of scsynth's `LocalBuf`, `MaxLocalBufs`, `SetBuf` and `ClearBuf`
//! (`DelayUGens.cpp`).
//!
//! A def's header declares how many local buffers its synths have (scsynth's `mNumLocalSndBufs`); a
//! version 1 or 2 def has none. A `LocalBuf` names one by index and allocates it when the synth
//! starts, from its `numChannels` and `numFrames` inputs, whatever they are wired to: the synth's
//! pool block grows to append the storage, so a synth's local buffers stay in one region beside its
//! other state. Any buffer consumer (`BufWr`, `BufRd`, `FFT`, ...) addresses it by number,
//! `buffer-table capacity + index` (scsynth's `world->mNumSndBufs + bufnum`), which the buffer io
//! free fns resolve to the local storage. Growing the block may copy the synth's earlier state
//! once, on its first block, where scsynth allocates each buffer separately.
//!
//! `SetBuf` and `ClearBuf` apply their write once, in their constructor, as scsynth does - before any
//! unit's first calc (their first `process` runs as their constructor). Both output a constant `0`
//! as scsynth does; sclang reads the buffer number from the `LocalBuf` itself (`.set`/`.clear`
//! return the receiver), never from these units' outputs.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::env::cvtt;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{
    self, BuiltUnit, DoneAction, Inputs, ProcessCtx, Unit, unit_spec, unit_spec_local_buf,
};

/// `LocalBuf(numFrames, numChannels)`, with inputs `[bufnum, numChannels, numFrames]`: allocates
/// local buffer `bufnum` and outputs its buffer number, or `-1` when it allocates none - the def
/// has no local buffers or `bufnum` is out of range, an earlier `LocalBuf` holds it, the shape is
/// under one channel or frame, or the pool cannot hold it, which also marks it done. Scalar rate;
/// the storage persists across blocks and is freed with the synth.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LocalBuf {
    /// This unit's place among the def's `LocalBuf`s.
    place: u32,
    /// The constructor's output.
    fbufnum: f32,
    /// `1` once the allocation failed, which runs `ClearUnitOutputs` (`ClearUnitOnMemFailed`).
    cleared: u32,
}

/// `LocalBuf_Ctor` up to its `RTAlloc` (DelayUGens.cpp:582-640): the local buffer it allocates, as
/// `(bufnum, channels, frames)`, given the def's local buffer count, if no earlier `LocalBuf` holds
/// it.
fn request(ins: &Inputs<'_>, num_local_bufs: usize) -> Option<(usize, u32, u32)> {
    if num_local_bufs == 0 || ins.len() < 3 {
        return None;
    }
    // `(int)` of NaN or a float past `int` is undefined; x86 gives `INT_MIN`.
    let bufnum = usize::try_from(cvtt(ins.control(0))).ok()?;
    let [channels, frames] = [1, 2].map(|i| cvtt(ins.control(i)));
    let valid = bufnum < num_local_bufs && channels >= 1 && frames >= 1;
    valid.then_some((bufnum, channels as u32, frames as u32))
}

impl Unit for LocalBuf {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // `LocalBuf_Ctor` (DelayUGens.cpp:614-652); the synth appended the storage just before.
        self.fbufnum = -1.0;
        if let Some((bufnum, ..)) = request(&ctx.ins, ctx.local_bufs.len()) {
            match ctx.local_bufs.owner(bufnum) {
                // `ClearUnitIfMemFailed` (SC_Unit.h:96-101).
                0 => {
                    self.cleared = 1;
                    ctx.done.mark_done();
                }
                owner if owner == self.place + 1 => {
                    self.fbufnum = (unit::num_buffers(ctx.buffers) + bufnum) as f32;
                }
                _ => {}
            }
        }
        *ctx.outs.control(0) = self.fbufnum;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        if self.cleared != 0 {
            ctx.outs.audio(0).fill(0.0);
        } else {
            // `LocalBuf_Ctor` sets no calc function (undefined behaviour unless scalar); plyphon
            // holds.
            *ctx.outs.control(0) = self.fbufnum;
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`LocalBuf`].
pub struct LocalBufCtor;

impl UnitDef for LocalBufCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        let state = LocalBuf {
            place: ctx.local_bufs_so_far as u32,
            fbufnum: -1.0,
            cleared: 0,
        };
        Ok(unit_spec_local_buf(state, request))
    }
}

/// `MaxLocalBufs(count)`: what sclang wrote into version 1 and 2 defs to size the local buffers.
/// scsynth no longer reads it (`MaxLocalBufs_Ctor` only warns); its output stays `0`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct MaxLocalBufs {
    /// Padding for a non-zero state slot.
    _pad: u32,
}

impl Unit for MaxLocalBufs {
    fn init(&mut self, _ctx: &mut ProcessCtx<'_>) -> DoneAction {
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        *ctx.outs.control(0) = 0.0;
        DoneAction::Nothing
    }
}

/// Constructor for [`MaxLocalBufs`].
pub struct MaxLocalBufsCtor;

impl UnitDef for MaxLocalBufsCtor {
    fn build(&self, _ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(MaxLocalBufs { _pad: 0 }))
    }
}

/// `ClearBuf(buf)`: zeroes every sample of buffer `buf` once, when the synth is constructed. Outputs
/// a constant `0` (scsynth's `OUT0(0) = 0.f`). Works on world and graph-local buffers alike (they
/// share the buffer io resolution). A missing buffer is a no-op, like scsynth's "no valid buffer".
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ClearBuf {
    /// `0` until the one-time clear has run.
    done: u32,
}

impl Unit for ClearBuf {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // Clamp negative buffer numbers to 0, as scsynth's `CTOR_GET_BUF` does.
        let bufnum = ctx.ins.control(0).max(0.0) as usize;
        if self.done == 0 {
            self.done = 1;
            if let Some(mut buffer) = unit::buffer_at_mut(ctx.buffers, &mut ctx.local_bufs, bufnum)
            {
                buffer.data_mut().fill(0.0);
            }
        }
        *ctx.outs.control(0) = 0.0;
        DoneAction::Nothing
    }
}

/// Constructor for [`ClearBuf`].
pub struct ClearBufCtor;

impl UnitDef for ClearBufCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.is_empty() {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(ClearBuf { done: 0 }))
    }
}

/// `SetBuf(buf, offset, numValues, values...)`: writes `numValues` values into buffer `buf` starting
/// at flat (interleaved) sample `offset`, once, when the synth is constructed. Outputs a constant `0`
/// (scsynth's `OUT0(0) = 0.f`). The input layout matches scsynth's `SetBuf_Ctor` (`IN0(1)` offset,
/// `IN0(2)` count, values from `IN0(3)`); the write is clamped to the buffer's samples
/// (`sc_min(buf->samples, ...)`) and to the values actually supplied. Works on world and graph-local
/// buffers alike. A missing buffer is a no-op.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct SetBuf {
    /// `0` until the one-time write has run.
    done: u32,
}

impl SetBuf {
    const BUFNUM: usize = 0;
    const OFFSET: usize = 1;
    const NUM_VALUES: usize = 2;
    /// First value input index.
    const FIRST_VALUE: usize = 3;
}

impl Unit for SetBuf {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let ins = ctx.ins; // `Copy`; borrows the wires, not `ctx`, so we can also take the buffer.
        // Clamp negative buffer numbers to 0, as scsynth's `CTOR_GET_BUF` does.
        let bufnum = ins.control(Self::BUFNUM).max(0.0) as usize;
        if self.done == 0 {
            self.done = 1;
            if let Some(mut buffer) = unit::buffer_at_mut(ctx.buffers, &mut ctx.local_bufs, bufnum)
            {
                // A negative offset is clamped to 0 (scsynth would index below the buffer).
                let offset = ins.control(Self::OFFSET).max(0.0) as usize;
                let count = (ins.control(Self::NUM_VALUES).max(0.0) as usize)
                    .min(ins.len().saturating_sub(Self::FIRST_VALUE));
                let data = buffer.data_mut();
                let end = data.len().min(offset.saturating_add(count));
                for (j, slot) in data[offset.min(end)..end].iter_mut().enumerate() {
                    *slot = ins.control(Self::FIRST_VALUE + j);
                }
            }
        }
        *ctx.outs.control(0) = 0.0;
        DoneAction::Nothing
    }
}

/// Constructor for [`SetBuf`].
pub struct SetBufCtor;

impl UnitDef for SetBufCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < SetBuf::FIRST_VALUE {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(SetBuf { done: 0 }))
    }
}
