//! `Dbufwr` - a demand-rate buffer writer, plyphon's port of scsynth's `Dbufwr`.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::demand::{BuiltDemandUnit, DemandCtx, DemandUnit, demand_unit_spec};
use crate::unit::registry::{BuildContext, DemandUnitDef};
use plyphon_dsp::buffer::sc_loop;

/// `Dbufwr(input, bufnum, phase, loop)` in sclang, whose UGen inputs are `bufnum, phase, input, loop`:
/// on each demand, writes `input` into channel 0 of frame `phase` (truncated) of buffer `bufnum`,
/// wrapping into the buffer, or clamping to its ends when `loop` is 0, then returns `input`. A port of
/// scsynth's `Dbufwr_next`, in its order of pulls: `loop`, `bufnum`, `phase`, then `input`. An
/// exhausted (`NaN`) `bufnum`, `phase` or `input` returns `NaN` without pulling the rest; a missing or
/// empty buffer returns 0.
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

impl DemandUnit for Dbufwr {
    fn reset(&mut self, ctx: &mut DemandCtx<'_>) {
        ctx.reset(Self::LOOP);
        ctx.reset(Self::BUFNUM);
        ctx.reset(Self::PHASE);
        ctx.reset(Self::INPUT);
    }

    fn produce(&mut self, ctx: &mut DemandCtx<'_>) -> f32 {
        let looping = ctx.demand(Self::LOOP) as i32 != 0;
        let bufnum = ctx.demand(Self::BUFNUM);
        if bufnum.is_nan() {
            return f32::NAN;
        }
        let bufnum = bufnum.max(0.0) as usize;
        let Some((frames, channels)) = ctx
            .buffer(bufnum)
            .filter(|b| b.num_frames() > 0)
            .map(|b| (b.num_frames(), b.num_channels()))
        else {
            return 0.0;
        };
        let phase = ctx.demand(Self::PHASE);
        if phase.is_nan() {
            return f32::NAN;
        }
        let value = ctx.demand(Self::INPUT);
        if value.is_nan() {
            return f32::NAN;
        }
        // `loopMax`: whole buffer when looping, last frame when not (scsynth's bound).
        let loop_max = (frames - usize::from(!looping)) as f64;
        let (phase, _) = sc_loop(phase as f64, loop_max, looping);
        if let Some(mut buffer) = ctx.buffer_mut(bufnum) {
            buffer.set_flat(phase as i32 as usize * channels, value);
        }
        value
    }
}

/// Constructor for [`Dbufwr`].
pub struct DbufwrCtor;

impl DemandUnitDef for DbufwrCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltDemandUnit, BuildError> {
        if ctx.input_rates.len() != 4 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(demand_unit_spec(Dbufwr { _pad: 0 }))
    }
}
