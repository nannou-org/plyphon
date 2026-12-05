//! `PlayBuf` - plays a buffer back at a given rate, plyphon's port of scsynth's `PlayBuf`.

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{self, BuiltUnit, DoneAction, Inputs, Outputs, ProcessCtx, Unit, unit_spec};
use plyphon_dsp::interp::cubicinterp;
use plyphon_dsp::math;
use plyphon_dsp::rate::Rate;

/// `PlayBuf.ar(numChannels, bufnum, rate, trigger, startPos, loop, doneAction)`: reads consecutive
/// frames of buffer `bufnum`, one output per buffer channel, advancing the play head by `rate`
/// frames per sample with 4-point cubic interpolation (scsynth's `LOOP_BODY_4`). As in scsynth,
/// `rate` is in buffer frames per server
/// sample (multiply by a buffer-rate scale for natural-pitch playback of an off-rate buffer). On a
/// rising `trigger` the head jumps to `startPos`; at the end it either wraps (`loop != 0`) or holds
/// the last frame and fires `doneAction` once. Reading a missing buffer outputs silence.
///
/// `Pod` state for the rt-pool: `f64` head first, then the channel count, previous trigger, and three
/// `0`/`1` flags and a pad - six 4-byte fields, so `repr(C)` packs them with no implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PlayBuf {
    /// Play head, in fractional buffer frames.
    phase: f64,
    num_channels: u32,
    /// Previous trigger value, for rising-edge detection.
    prev_trig: f32,
    /// `0`/`1`: whether the head has been seeded with `startPos` yet.
    started: u32,
    /// `0`/`1`: whether the end-of-buffer done action has already fired (non-looping).
    done: u32,
    /// `0`/`1`: whether `rate` is audio-rate, scsynth's `PlayBuf_next_aa`/`_ak`.
    rate_audio: u32,
    _pad: u32,
}

impl PlayBuf {
    const BUFNUM: usize = 0;
    const RATE: usize = 1;
    const TRIG: usize = 2;
    const START: usize = 3;
    const LOOP: usize = 4;
    const DONE: usize = 5;

    fn silence(&self, outs: &mut Outputs<'_>) {
        for ch in 0..self.num_channels as usize {
            outs.audio(ch).fill(0.0);
        }
    }
}

impl Unit for PlayBuf {
    fn init(&mut self, _ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The constructor runs no calc; the output starts at zero.
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let fbufnum = ctx.ins.control(Self::BUFNUM);
        // `PlayBuf_next_aa`/`_ak` read any number past the world's buffers, a local one too, as
        // buffer 0 (DelayUGens.cpp:973-976, :1024-1027); the other calcs use `GET_BUF_SHARED`.
        let buffer = if self.rate_audio != 0 {
            let bufnum = fbufnum as usize;
            let world = bufnum < unit::num_buffers(ctx.buffers);
            unit::buffer_lookup(ctx.buffers, &ctx.local_bufs, if world { bufnum } else { 0 })
        } else {
            unit::buffer_at(ctx.buffers, &ctx.local_bufs, fbufnum.max(0.0) as usize)
        };
        let buffer = match buffer {
            Some(buffer) if buffer.num_frames() > 0 => buffer,
            _ => {
                self.silence(&mut ctx.outs);
                return DoneAction::Nothing;
            }
        };
        let frames = buffer.num_frames();
        let last = (frames - 1) as f64;

        let rate = read_input(&ctx.ins, Self::RATE, 1.0) as f64;
        let looping = read_input(&ctx.ins, Self::LOOP, 0.0) != 0.0;
        let start_pos = read_input(&ctx.ins, Self::START, 0.0) as f64;
        let trig = read_input(&ctx.ins, Self::TRIG, 0.0);
        let done_action = if ctx.ins.len() > Self::DONE {
            DoneAction::from_code(ctx.ins.control(Self::DONE))
        } else {
            DoneAction::Nothing
        };

        if self.started == 0 {
            self.phase = start_pos.clamp(0.0, last);
            self.started = 1;
        }
        // A rising trigger restarts playback from `startPos`.
        if self.prev_trig <= 0.0 && trig > 0.0 {
            self.phase = start_pos.clamp(0.0, last);
            self.done = 0;
        }
        self.prev_trig = trig;

        let mut action = DoneAction::Nothing;
        let block = ctx.outs.audio(0).len();
        for i in 0..block {
            let floor = math::floor(self.phase);
            let frac = (self.phase - floor) as f32;
            let i1 = floor as usize;
            // 4-point cubic interpolation, scsynth's `LOOP_BODY_4`: taps wrap when looping, clamp
            // to the buffer ends when not.
            let (i0, i2, i3) = if looping {
                (
                    (i1 + frames - 1) % frames,
                    (i1 + 1) % frames,
                    (i1 + 2) % frames,
                )
            } else {
                (
                    i1.saturating_sub(1),
                    (i1 + 1).min(frames - 1),
                    (i1 + 2).min(frames - 1),
                )
            };
            for ch in 0..self.num_channels as usize {
                ctx.outs.audio(ch)[i] = cubicinterp(
                    frac,
                    buffer.sample(i0, ch),
                    buffer.sample(i1, ch),
                    buffer.sample(i2, ch),
                    buffer.sample(i3, ch),
                );
            }

            self.phase += rate;
            if looping {
                self.phase = math::rem_euclid(self.phase, frames as f64);
            } else if self.phase > last {
                self.phase = last;
                if self.done == 0 {
                    self.done = 1;
                    action = action.max(done_action);
                }
            } else if self.phase < 0.0 {
                self.phase = 0.0;
                if self.done == 0 {
                    self.done = 1;
                    action = action.max(done_action);
                }
            }
        }
        // Reaching the end marks the unit done (scsynth's `mDone`), so a watcher can observe it even
        // when the done action is 0. Re-armed by a rising trigger clearing `self.done`.
        if self.done != 0 {
            ctx.done.mark_done();
        }
        action
    }
}

/// Read input `i` as a single value, or `default` if the unit was built with fewer inputs.
fn read_input(ins: &Inputs<'_>, i: usize, default: f32) -> f32 {
    if ins.len() > i {
        ins.control(i)
    } else {
        default
    }
}

/// Constructor for [`PlayBuf`]. The output count (the buffer's channel count) is fixed here.
pub struct PlayBufCtor;

impl UnitDef for PlayBufCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(PlayBuf {
            phase: 0.0,
            num_channels: ctx.num_outputs as u32,
            prev_trig: 0.0,
            started: 0,
            done: 0,
            rate_audio: (ctx.input_rates.get(PlayBuf::RATE) == Some(&Rate::Audio)) as u32,
            _pad: 0,
        }))
    }
}
