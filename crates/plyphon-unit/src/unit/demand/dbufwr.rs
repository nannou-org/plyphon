//! `Dbufwr` - a demand-rate buffer writer, plyphon's port of scsynth's `Dbufwr`.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::demand::{BuiltDemandUnit, DemandCtx, DemandUnit, demand_unit_spec};
use crate::unit::env::cvtt;
use crate::unit::registry::{BuildContext, DemandUnitDef};
use plyphon_dsp::buffer::sc_loop;

/// `Dbufwr(input, bufnum, phase, loop)` in sclang, whose UGen inputs are `bufnum, phase, input, loop`:
/// on each demand, writes `input` into channel 0 of frame `phase` (truncated) of buffer `bufnum`,
/// wrapping into the buffer, or clamping to its ends when `loop` is 0, then returns `input`. A port of
/// scsynth's `Dbufwr_next` (DemandUGens.cpp:2273-2305), in its order of pulls: `loop`, `bufnum`,
/// `phase`, then `input`. An exhausted (`NaN`) `bufnum`, `phase` or `input` returns `NaN` without
/// pulling the rest; a missing buffer returns 0. A reset resets `phase` and `input` only past the same
/// checks, which set the output instead.
///
/// Stateless: the `Pod` state is just padding for a non-zero slot.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Dbufwr {
    _pad: u32,
}

impl Dbufwr {
    const BUFNUM: usize = 0;
    const PHASE: usize = 1;
    const INPUT: usize = 2;
    const LOOP: usize = 3;
}

/// `(int32)loop != 0`. A NaN converts with undefined behaviour in scsynth; plyphon follows x86,
/// whose `INT_MIN` loops.
pub(crate) fn looping(value: f32) -> bool {
    cvtt(value) != 0
}

/// scsynth's `D_GET_BUF` and `D_CHECK_BUF` (DemandUGens.cpp:2154-2196) on the `bufnum` value
/// `fbufnum`: the buffer number, or the output to write and return with (`NaN` for a `NaN` number, 0
/// for no buffer).
pub(crate) fn get_buf(ctx: &DemandCtx<'_>, fbufnum: f32) -> Result<usize, f32> {
    if fbufnum.is_nan() {
        return Err(f32::NAN);
    }
    let bufnum = fbufnum.max(0.0) as usize;
    ctx.buffer(bufnum).map(|_| bufnum).ok_or(0.0)
}

/// The flat index of channel 0 of the frame `sc_loop` puts `phase` at in a buffer of `frames`
/// frames and `channels` channels, bounded by `bufFrames` when looping, else `bufFrames - 1` in
/// `uint32`, which an empty buffer wraps. As in x86 scsynth, `(int32)` gives `INT_MIN` for a NaN or
/// out-of-range frame (undefined behaviour), and `iphase * bufChannels` wraps in `uint32`.
pub(crate) fn frame(phase: f32, frames: usize, channels: usize, looping: bool) -> usize {
    let frames = frames as u32;
    let loop_max = if looping {
        frames
    } else {
        frames.wrapping_sub(1)
    };
    let iphase = cvtt(sc_loop(phase as f64, loop_max as f64, looping).0) as u32;
    iphase.wrapping_mul(channels as u32) as usize
}

impl DemandUnit for Dbufwr {
    fn reset(&mut self, ctx: &mut DemandCtx<'_>) {
        ctx.reset(Self::LOOP);
        let fbufnum = ctx.reset(Self::BUFNUM);
        match get_buf(ctx, fbufnum) {
            Ok(_) => {
                ctx.reset(Self::PHASE);
                ctx.reset(Self::INPUT);
            }
            Err(out) => ctx.set_output(out),
        }
    }

    fn init(&mut self, ctx: &mut DemandCtx<'_>) {
        self.reset(ctx);
        ctx.set_output(0.0);
    }

    fn produce(&mut self, ctx: &mut DemandCtx<'_>) -> f32 {
        let looping = looping(ctx.demand(Self::LOOP));
        let fbufnum = ctx.demand(Self::BUFNUM);
        let bufnum = match get_buf(ctx, fbufnum) {
            Ok(bufnum) => bufnum,
            Err(out) => return out,
        };
        let phase = ctx.demand(Self::PHASE);
        if phase.is_nan() {
            return f32::NAN;
        }
        let value = ctx.demand(Self::INPUT);
        if value.is_nan() {
            return f32::NAN;
        }
        if let Some(mut buffer) = ctx.buffer_mut(bufnum) {
            let index = frame(phase, buffer.num_frames(), buffer.num_channels(), looping);
            // A write off the buffer is undefined behaviour in scsynth; plyphon skips it.
            buffer.set_flat(index, value);
        }
        value
    }
}

/// Constructor for [`Dbufwr`].
pub struct DbufwrCtor;

impl DemandUnitDef for DbufwrCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltDemandUnit, BuildError> {
        if ctx.input_rates.len() < 4 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(demand_unit_spec(Dbufwr { _pad: 0 }))
    }
}
