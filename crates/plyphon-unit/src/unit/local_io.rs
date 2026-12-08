//! `LocalIn` / `LocalOut` - a synth's private feedback bus, plyphon's port of scsynth's local
//! buffers.
//!
//! Declared local buses keep separate audio and control channels and a last-write tick.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{
    BuiltUnit, DoneAction, MAX_LABEL, MAX_VALUES, NodeMsg, NodeMsgKind, ProcessCtx, Unit, unit_spec,
};

/// `LocalIn.ar(numChannels)`: reads the synth's private feedback bus - the value `LocalOut` wrote on
/// the previous block. The output count fixes the bus width for the whole synth.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LocalIn {
    num_channels: u32,
}

impl Unit for LocalIn {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let available = ctx.local.num_channels();
        if ctx.local.is_declared() && self.num_channels as usize > available {
            ctx.node_msgs.push(NodeMsg {
                node: ctx.node_id,
                reply_id: -1,
                kind: NodeMsgKind::LocalInWidth {
                    audio: core::ptr::eq(ctx.own, ctx.audio),
                    channels: (available != 0).then_some(self.num_channels),
                },
                label: [0; MAX_LABEL],
                label_len: 0,
                values: [0.0; MAX_VALUES],
                num_values: 0,
            });
        }
        self.process(ctx)
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let channels = self.num_channels as usize;
        for ch in 0..channels {
            let dst = ctx.outs.audio(ch);
            if ctx.local.is_declared() {
                if channels > ctx.local.num_channels() {
                    dst.fill(0.0);
                } else if ctx.local.is_recent(ch) {
                    dst.copy_from_slice(&ctx.local.channel(ch)[..dst.len()]);
                } else {
                    dst.fill(ctx.ins.control(ch));
                }
            } else {
                let src = ctx.local.channel(ch);
                if src.len() == dst.len() {
                    dst.copy_from_slice(src);
                } else {
                    dst.fill(0.0);
                }
            }
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`LocalIn`].
pub struct LocalInCtor;

impl UnitDef for LocalInCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        // Enforce the constructor assertions even when built without debug assertions.
        if ctx.explicit_local_bufs
            && (ctx.num_outputs == 0 || ctx.input_rates.len() != ctx.num_outputs)
        {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(LocalIn {
            num_channels: ctx.num_outputs as u32,
        }))
    }
}

/// `LocalOut.ar(signals)`: writes its inputs to the synth's private feedback bus, overwriting last
/// block's contents. Makes no sound itself; a `LocalIn` reads the written values next block. Writes
/// nothing unless its input count equals the bus width the `LocalIn` declares.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LocalOut {
    num_channels: u32,
}

impl Unit for LocalOut {
    fn init(&mut self, _ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The constructor runs no calc; the output starts at zero.
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let channels = self.num_channels as usize;
        let capacity = ctx.local.num_channels();
        if channels > capacity || !ctx.local.is_declared() && channels != capacity {
            return DoneAction::Nothing;
        }
        for ch in 0..channels {
            let src = if ctx.local.is_declared() {
                ctx.ins.signal(ch)
            } else {
                ctx.ins.audio(ch)
            };
            ctx.local.write(ch, src);
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`LocalOut`]. Its inputs are the signals to write, one per local channel.
pub struct LocalOutCtor;

impl UnitDef for LocalOutCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(LocalOut {
            num_channels: ctx.input_rates.len() as u32,
        }))
    }
}
