//! `Dbufwr` - a demand-rate buffer writer, plyphon's port of scsynth's `Dbufwr`.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::demand::{BuiltDemandUnit, DemandCtx, DemandUnit, demand_unit_spec};
use crate::unit::registry::{BuildContext, DemandUnitDef};
use plyphon_dsp::buffer::sc_loop;

/// `Dbufwr(bufnum, phase, input, loop)` writes its value to the first channel of the requested frame.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Dbufwr {
    _pad: u32,
}

impl DemandUnit for Dbufwr {
    fn reset(&mut self, ctx: &mut DemandCtx<'_>) {
        ctx.reset_buffer(3, 1..3);
    }

    fn produce(&mut self, ctx: &mut DemandCtx<'_>) -> f32 {
        let loop_input = ctx.demand_at_sample(3);
        let looping = loop_input as i32 != 0 || loop_input.is_nan();
        let fbufnum = ctx.demand_at_sample(0);
        if fbufnum.is_nan() {
            return fbufnum;
        }
        let bufnum = ctx.buffer_number(fbufnum);
        let Some(buffer) = ctx.buffer(bufnum).filter(|buffer| buffer.num_frames() > 0) else {
            ctx.mark_done();
            return 0.0;
        };
        let limit = (buffer.num_frames() - usize::from(!looping)) as f64;
        let channels = buffer.num_channels();
        let phase = ctx.demand_at_sample(1);
        if phase.is_nan() {
            return phase;
        }
        let value = ctx.demand_at_sample(2);
        if value.is_nan() {
            return value;
        }
        let (frame, done) = sc_loop(phase as f64, limit, looping);
        if done {
            ctx.mark_done();
        }
        let index = frame as usize * channels;
        if let Some(mut buffer) = ctx.buffer_mut(bufnum) {
            buffer.set_flat(index, value);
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
