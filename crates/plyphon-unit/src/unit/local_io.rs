//! `LocalIn` / `LocalOut` - a synth's local audio and control buses, plyphon's ports of scsynth's
//! `LocalIn` and `LocalOut` (IOUGens.cpp:2226-2584).
//!
//! The def's header declares how many channels each bus has. `LocalOut` writes from channel 0, the
//! first writer in a tick copying and later ones adding; `LocalIn` reads from channel 0 what was
//! written this tick or the one before, else its default input. A `LocalIn` before its `LocalOut`
//! in the unit list therefore reads the previous tick: a one-block feedback delay.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{self, BuiltUnit, DoneAction, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::rate::Rate;

/// `LocalIn.ar(numChannels, default)` / `LocalIn.kr`: reads the synth's local audio or control bus.
/// A channel a `LocalOut` wrote this tick or the one before reads the bus, any other its default
/// input. With fewer bus channels than outputs it outputs zeros.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LocalIn {
    num_channels: u32,
    /// `1` for the local audio bus (`LocalIn.ar`), `0` for the control bus.
    audio: u32,
    /// `1` once the constructor found the bus wide enough.
    live: u32,
}

impl Unit for LocalIn {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let channels = ctx.local.num_channels(self.audio != 0);
        self.live = (self.num_channels as usize <= channels) as u32;
        // `LocalIn_Ctor` runs the unreblocked calc; with every stamp unset it reads the same.
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        for i in 0..self.num_channels as usize {
            let out = ctx.outs.audio(i);
            if self.live == 0 {
                out.fill(0.0);
            } else if let Some(bus) = unit::local_in(&ctx.local, self.audio != 0, i) {
                out.copy_from_slice(&bus[..out.len()]);
            } else {
                out.fill(ctx.ins.control(i));
            }
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`LocalIn`]. Its inputs are the channels' defaults, one per output.
pub struct LocalInCtor;

impl UnitDef for LocalInCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        // scsynth asserts one default per channel and reads past its inputs without one.
        if ctx.input_rates.len() < ctx.num_outputs {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(LocalIn {
            num_channels: ctx.num_outputs as u32,
            audio: (ctx.rate == Rate::Audio) as u32,
            live: 0,
        }))
    }
}

/// `LocalOut.ar(signals)` / `LocalOut.kr`: writes its inputs to the synth's local audio or control
/// bus from channel 0, adding to a channel another `LocalOut` wrote this tick. Makes no sound
/// itself. With fewer bus channels than inputs it writes nothing.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LocalOut {
    /// `1` for the local audio bus (`LocalOut.ar`), `0` for the control bus.
    audio: u32,
    /// `1` once the constructor found the bus wide enough.
    live: u32,
}

impl Unit for LocalOut {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let channels = ctx.local.num_channels(self.audio != 0);
        self.live = (ctx.ins.len() <= channels) as u32;
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // A failed `LocalOut_Ctor` sets no calc function (undefined behaviour); plyphon skips it.
        if self.live != 0 {
            for i in 0..ctx.ins.len() {
                unit::local_out(&mut ctx.local, self.audio != 0, i, ctx.ins.signal(i));
            }
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`LocalOut`]. Its inputs are the signals to write, one per channel.
pub struct LocalOutCtor;

impl UnitDef for LocalOutCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(LocalOut {
            audio: (ctx.rate == Rate::Audio) as u32,
            live: 0,
        }))
    }
}
