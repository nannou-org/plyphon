//! `Dbufrd` - a demand-rate buffer reader, plyphon's port of scsynth's `Dbufrd`.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::demand::{BuiltDemandUnit, DemandCtx, DemandUnit, demand_unit_spec};
use crate::unit::registry::{BuildContext, DemandUnitDef};
use plyphon_dsp::buffer::sc_loop;

/// `Dbufrd(bufnum, phase, loop)` reads the first channel of the requested frame.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Dbufrd {
    _pad: u32,
}

impl DemandUnit for Dbufrd {
    fn reset(&mut self, ctx: &mut DemandCtx<'_>) {
        ctx.reset_buffer(2, 1..2);
    }

    fn produce(&mut self, ctx: &mut DemandCtx<'_>) -> f32 {
        let looping = ctx.buffer_loop(2);
        let fbufnum = ctx.demand(0);
        if fbufnum.is_nan() {
            return f32::NAN;
        }
        let bufnum = ctx.buffer_number(fbufnum);
        let Some(buffer) = ctx.buffer(bufnum).filter(|buffer| buffer.num_frames() > 0) else {
            ctx.mark_done();
            return 0.0;
        };
        let limit = (buffer.num_frames() - usize::from(!looping)) as f64;
        let channels = buffer.num_channels();
        let phase = ctx.demand(1);
        if phase.is_nan() {
            return f32::NAN;
        }
        let (frame, done) = sc_loop(phase as f64, limit, looping);
        if done {
            ctx.mark_done();
        }
        // A non-finite wrapped phase has no native frame index. Rust maps NaN to frame zero.
        let index = frame as usize * channels;
        // When the phase wraps to the end, scsynth reads past the buffer and plyphon reads 0.
        ctx.buffer(bufnum).map_or(0.0, |buffer| {
            buffer.data().get(index).copied().unwrap_or(0.0)
        })
    }
}

/// Constructor for [`Dbufrd`].
pub struct DbufrdCtor;

impl DemandUnitDef for DbufrdCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltDemandUnit, BuildError> {
        if ctx.input_rates.len() != 3 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(demand_unit_spec(Dbufrd { _pad: 0 }))
    }
}
