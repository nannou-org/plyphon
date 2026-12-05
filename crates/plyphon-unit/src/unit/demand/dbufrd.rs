//! `Dbufrd` - a demand-rate buffer reader, plyphon's port of scsynth's `Dbufrd`.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::demand::dbufwr::{frame, get_buf, looping};
use crate::unit::demand::{BuiltDemandUnit, DemandCtx, DemandUnit, demand_unit_spec};
use crate::unit::registry::{BuildContext, DemandUnitDef};

/// `Dbufrd(bufnum, phase, loop)`: on each demand, reads channel 0 of frame `phase` (truncated) of
/// buffer `bufnum`, wrapping into the buffer, or clamping to its ends when `loop` is 0. A port of
/// scsynth's `Dbufrd_next` (DemandUGens.cpp:2236-2260), in its order of pulls: `loop`, `bufnum`, then
/// `phase`. An exhausted (`NaN`) `bufnum` or `phase` returns `NaN`; a missing buffer returns 0. A
/// reset resets `phase` only past the same checks, which set the output instead.
///
/// Stateless: each read is computed fresh, so the `Pod` state is just padding for a non-zero slot.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Dbufrd {
    _pad: u32,
}

impl Dbufrd {
    const BUFNUM: usize = 0;
    const PHASE: usize = 1;
    const LOOP: usize = 2;
}

impl DemandUnit for Dbufrd {
    fn reset(&mut self, ctx: &mut DemandCtx<'_>) {
        ctx.reset(Self::LOOP);
        let fbufnum = ctx.reset(Self::BUFNUM);
        match get_buf(ctx, fbufnum) {
            Ok(_) => _ = ctx.reset(Self::PHASE),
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
        let Some(buffer) = ctx.buffer(bufnum) else {
            return 0.0;
        };
        let index = frame(phase, buffer.num_frames(), buffer.num_channels(), looping);
        // A read off the buffer, undefined behaviour in scsynth, gives 0. A phase that loops to NaN
        // lands there unless the channel count is even, which wraps it to frame 0.
        buffer.data().get(index).copied().unwrap_or(0.0)
    }
}

/// Constructor for [`Dbufrd`].
pub struct DbufrdCtor;

impl DemandUnitDef for DbufrdCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltDemandUnit, BuildError> {
        if ctx.input_rates.len() < 3 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(demand_unit_spec(Dbufrd { _pad: 0 }))
    }
}
