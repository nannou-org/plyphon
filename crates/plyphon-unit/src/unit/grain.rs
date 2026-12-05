//! Granular-synthesis UGens - plyphon's ports of scsynth's `GrainSin`/`GrainFM`/`GrainIn`/`GrainBuf`,
//! `TGrains` and `Warp1` (`GrainUGens.cpp`, `DelayUGens.cpp`).
//!
//! Most are a bank of short overlapping *grains* spawned on a rising trigger. A grain is a windowed
//! tone (a sine for `GrainSin`, an FM pair for `GrainFM`, a live input for `GrainIn`, a buffer read for
//! `GrainBuf`/`TGrains`) that fades in and out over `dur` seconds and is panned across the output
//! channels. The grains live in a fixed in-struct array (no allocation); a finished grain is removed by
//! swapping the last active grain into its slot. The default window is scsynth's inline `sin²` (Hann)
//! recurrence; an `envbufnum >= 0` reads a user buffer as the window instead.
//!
//! `Warp1` is the exception: a self-triggering granular time-stretcher with no trigger input. Each
//! output channel runs its own grain cloud over its own channel of the buffer, so its per-channel
//! grain banks live in [auxiliary memory](crate::unit::Aux) sized from the channel count,
//! and its window sizes are randomised from the synth's random stream
//! ([`ProcessCtx::rgen`](crate::unit::ProcessCtx::rgen)).

use bytemuck::{Pod, Zeroable};

use crate::error::BuildError;
use crate::unit::LocalBufs;
use crate::unit::env::{cvtt, uint32};
use crate::unit::io::{buffer_at, buffer_lookup};
use crate::unit::registry::{BuildContext, UnitDef};
use crate::unit::{
    BuiltUnit, DemandAccess, DemandWorld, DoneAction, Inputs, Outputs, ProcessCtx, Unit,
    demand_next, unit_spec, unit_spec_aux,
};
use plyphon_dsp::buffer::{BufView, BufferTable};
use plyphon_dsp::interp::{cubicinterp, lininterp};
use plyphon_dsp::math;
use plyphon_dsp::ops;
use plyphon_dsp::rate::Rate;
use plyphon_dsp::wavetable::lookup_cycle;

/// scsynth's fixed cap on `Warp1`'s output channels (`WarpWinGrain mGrains[16][kMaxGrains]`); the
/// per-channel grain counters live in fixed arrays of this length in the unit's `Pod` state.
const MAX_WARP_CHANNELS: usize = 16;

/// Maximum simultaneous grains per unit (scsynth's fixed `kMaxGrains`, also the plyphon cap on the
/// `maxGrains` input).
const MAX_GRAINS: usize = 64;

/// Read the window buffer `win` at fractional position `pos` with linear interpolation (0 out of range).
fn sample_window(win: Option<&[f32]>, pos: f64) -> f32 {
    match win {
        Some(w) if w.len() >= 2 => {
            let i = pos as usize;
            let a = w.get(i).copied().unwrap_or(0.0);
            let b = w.get(i + 1).copied().unwrap_or(0.0);
            a + (b - a) * (pos - i as f64) as f32
        }
        _ => 0.0,
    }
}

/// The default `sin²` (Hann) window amplitude, advancing the recurrence `y0 = b1*y1 - y2; amp = y1²`.
fn default_window_amp(b1: f64, y1: &mut f64, y2: &mut f64) -> f32 {
    let amp = (*y1 * *y1) as f32;
    let y0 = b1 * *y1 - *y2;
    *y2 = *y1;
    *y1 = y0;
    amp
}

/// The current grain-window amplitude, advancing the window state. For the default window (`win_type <
/// 0`) this is the `sin²` recurrence; otherwise it interpolates the custom window buffer `win`.
fn window_amp(
    win_type: f32,
    b1: f64,
    y1: &mut f64,
    y2: &mut f64,
    win_pos: &mut f64,
    win_inc: f64,
    win: Option<&[f32]>,
) -> f32 {
    if win_type < 0.0 {
        default_window_amp(b1, y1, y2)
    } else {
        let amp = sample_window(win, *win_pos);
        *win_pos += win_inc;
        amp
    }
}

/// scsynth's `CALC_NEXT_GRAIN_AMP` (GrainUGens.cpp:446-451): advance the window state a sample and
/// return its amplitude there.
fn next_window_amp(
    win_type: f32,
    b1: f64,
    y1: &mut f64,
    y2: &mut f64,
    win_pos: &mut f64,
    win_inc: f64,
    win: Option<&[f32]>,
) -> f32 {
    if win_type < 0.0 {
        let y0 = b1 * *y1 - *y2;
        *y2 = *y1;
        *y1 = y0;
        (y0 * y0) as f32
    } else {
        *win_pos += win_inc;
        sample_window(win, *win_pos)
    }
}

/// A grain's start channel and equal-power pan gains for `pan` across `num_out` output channels
/// (scsynth's `CALC_GRAIN_PAN`), scaled by `amp` (`TGrains`; 1 for the other units). The `cos`/`sin`
/// of the float angle are C's double ones, and so is the product with `amp`.
fn grain_pan(pan: f32, num_out: usize, amp: f32) -> (usize, f32, f32) {
    use core::f32::consts::FRAC_PI_2;
    let amp = amp as f64;
    let gains = |angle: f32| {
        let angle = angle as f64;
        (
            (amp * math::cos(angle)) as f32,
            (amp * math::sin(angle)) as f32,
        )
    };
    if num_out > 2 {
        let pan = ops::wrap(pan * 0.5, 0.0, 1.0);
        let cpan = num_out as f32 * pan + 0.5;
        let ipan = math::floor(cpan);
        let mut chan = ipan as usize;
        if chan >= num_out {
            chan -= num_out;
        }
        let (pan1, pan2) = gains((cpan - ipan) * FRAC_PI_2);
        (chan, pan1, pan2)
    } else if num_out == 2 {
        let (pan1, pan2) = gains((pan * 0.5 + 0.5).clamp(0.0, 1.0) * FRAC_PI_2);
        (0, pan1, pan2)
    } else {
        (0, amp as f32, 0.0)
    }
}

/// A `TGrains` grain's length in samples, `sc_max(4., floor(dur * SAMPLERATE))` (DelayUGens.cpp:
/// 5487-5489). The `(int)` of a NaN or out-of-range length is undefined behaviour in scsynth;
/// plyphon takes x86's `INT_MIN`, which plays nothing.
fn grain_counter(dur: f32, sample_rate: f64) -> i32 {
    let len = math::floor(dur as f64 * sample_rate);
    cvtt(if 4.0 > len { 4.0 } else { len })
}

/// A `GrainIn`, `GrainSin`, `GrainFM` or `GrainBuf` grain's length, `sc_max(4., dur * SAMPLERATE)`
/// in double (GrainUGens.cpp:550-552), which seeds its window unrounded, and its counter. The
/// `(int)` of a NaN or out-of-range length is undefined behaviour in scsynth; plyphon takes x86's
/// `INT_MIN`, which plays nothing.
fn grain_len(dur: f32, sample_rate: f64) -> (f64, i32) {
    let len = dur as f64 * sample_rate;
    let len = if 4.0 > len { 4.0 } else { len };
    (len, cvtt(len))
}

/// Seed a grain's window state from its length and window type (`win_type` = `envbufnum`, `< 0` for the
/// default `sin²` window), as `GET_GRAIN_INIT_AMP` (GrainUGens.cpp:409-420). Returns `(b1, y1, y2,
/// win_pos, win_inc)`.
fn init_window(win_type: f32, len: f64, win: Option<&[f32]>) -> (f64, f64, f64, f64, f64) {
    if win_type < 0.0 {
        let w = core::f64::consts::PI / len;
        (2.0 * math::cos(w), math::sin(w), 0.0, 0.0, 0.0)
    } else {
        let win_samples = win.map(<[f32]>::len).unwrap_or(0);
        (0.0, 0.0, 0.0, 0.0, win_samples as f64 / len)
    }
}

/// Bind the pan target channels out of `outs` once per grain render: the grain's primary channel
/// and (for multichannel output) the wrapped neighbour it pans against - so the per-sample
/// accumulate ([`pan_out`]) indexes pre-bound slices instead of re-slicing the scratch twice per
/// sample.
fn pan_channels<'a>(
    outs: &'a mut Outputs<'_>,
    chan: usize,
    num_out: usize,
) -> (&'a mut [f32], Option<&'a mut [f32]>) {
    if num_out > 1 {
        let chan2 = if chan + 1 >= num_out { 0 } else { chan + 1 };
        match outs.audio_pair(chan, chan2) {
            Some((c1, c2)) => (c1, Some(c2)),
            // Unreachable (`chan2 != chan` whenever `num_out > 1`, and both are in scratch
            // range); degrade to silence rather than panic - `pan_out` writes through `get_mut`.
            None => (&mut [], None),
        }
    } else {
        (outs.audio(chan), None)
    }
}

/// Accumulate `value * pan` into the grain's pre-bound pan channels at sample `j`.
#[inline]
fn pan_out(
    ch1: &mut [f32],
    ch2: &mut Option<&mut [f32]>,
    j: usize,
    value: f32,
    pan1: f32,
    pan2: f32,
) {
    if let Some(o) = ch1.get_mut(j) {
        *o += value * pan1;
    }
    if let Some(o) = ch2.as_mut().and_then(|c2| c2.get_mut(j)) {
        *o += value * pan2;
    }
}

/// The window buffer for `envbufnum` (`< 0` -> the default window, `None`): a world buffer, as
/// scsynth's `GET_GRAIN_WIN_RELAXED` reads it each block (GrainUGens.cpp:220-229).
fn env_buffer(buffers: &BufferTable, envbufnum: f32) -> Option<&[f32]> {
    if envbufnum >= 0.0 {
        buffers.get(envbufnum as usize).map(|b| b.data())
    } else {
        None
    }
}

/// Whether scsynth's `getGrainWin` (GrainUGens.cpp:231-249) starts a grain on window `envbufnum`: the
/// default window or a world buffer with data, not a number past the world's buffers. A NaN window
/// indexes with undefined behaviour in scsynth; plyphon starts no grain.
fn grain_win(buffers: &BufferTable, envbufnum: f32) -> bool {
    envbufnum < buffers.capacity() as f32
        && (envbufnum < 0.0 || env_buffer(buffers, envbufnum).is_some())
}

/// A playing grain's window, or `None` at a window buffer without data, where
/// `GET_GRAIN_AMP_PARAMS` (GrainUGens.cpp:454-467) breaks out of the active grains: neither that
/// grain nor a later one plays or counts down for the block.
fn active_window(buffers: &BufferTable, win_type: f32) -> Option<Option<&[f32]>> {
    let win = env_buffer(buffers, win_type);
    (win_type < 0.0 || win.is_some()).then_some(win)
}

/// `ctx`'s outputs and demand plan, and the world a demand pull reaches, borrowed apart. A spawn
/// reads its inputs with [`demand_next`] at `off + 1`, scsynth's `GRAIN_IN_AT`.
fn demand_parts<'c, 'a>(
    ctx: &'c mut ProcessCtx<'a>,
) -> (
    &'c mut Outputs<'a>,
    &'c mut DemandAccess<'a>,
    DemandWorld<'c, 'a>,
) {
    let world = DemandWorld {
        buffers: &mut *ctx.buffers,
        local_bufs: &mut ctx.local_bufs,
        node_id: ctx.node_id,
        node_msgs: &mut ctx.node_msgs,
        buf_counter: ctx.buf_counter,
        rgen: &mut *ctx.rgen,
        fft: ctx.fft,
    };
    (&mut ctx.outs, &mut ctx.demand, world)
}

/// Call `spawn(off)` at each rising edge of the trigger over the block, and return the new previous
/// value. An audio-rate trigger is scanned per sample; a control-rate one fires at most once (offset 0).
fn scan_triggers(
    trig_audio: bool,
    prev: f32,
    ctrl: f32,
    audio: &[f32],
    mut spawn: impl FnMut(usize),
) -> f32 {
    if trig_audio {
        let mut p = prev;
        for (i, &t) in audio.iter().enumerate() {
            if p <= 0.0 && t > 0.0 {
                spawn(i);
            }
            p = t;
        }
        p
    } else {
        if prev <= 0.0 && ctrl > 0.0 {
            spawn(0);
        }
        ctrl
    }
}

/// One grain of [`GrainSin`]: a windowed sine.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GrainSinG {
    b1: f64,
    y1: f64,
    y2: f64,
    win_pos: f64,
    win_inc: f64,
    phase: f64,
    inc: f64,
    counter: i32,
    chan: i32,
    pan1: f32,
    pan2: f32,
    win_type: f32,
    _pad: u32,
}

impl GrainSinG {
    /// Render this grain from output sample `off` to the end of the block (or the end of the grain),
    /// accumulating into `outs`; returns `true` once the grain is finished.
    fn render(
        &mut self,
        outs: &mut Outputs<'_>,
        block: usize,
        off: usize,
        table: &[f32],
        win: Option<&[f32]>,
        num_out: usize,
    ) -> bool {
        let n = (block - off).min(self.counter.max(0) as usize);
        let chan = self.chan as usize;
        let (ch1, mut ch2) = pan_channels(outs, chan, num_out);
        for j in off..off + n {
            let osc = lookup_cycle(table, self.phase as f32);
            let amp = window_amp(
                self.win_type,
                self.b1,
                &mut self.y1,
                &mut self.y2,
                &mut self.win_pos,
                self.win_inc,
                win,
            );
            pan_out(ch1, &mut ch2, j, amp * osc, self.pan1, self.pan2);
            let p = self.phase + self.inc;
            self.phase = p - math::floor(p);
            self.counter -= 1;
        }
        self.counter <= 0
    }
}

/// `GrainSin.ar(numChannels, trigger, dur, freq, pan, envbufnum, maxGrains)`: granular synthesis with
/// windowed sine grains. A rising `trigger` spawns a grain of length `dur` at frequency `freq`, panned
/// by `pan` across the `numChannels` outputs. `envbufnum` selects a window buffer (`-1` for the default
/// `sin²` window); `maxGrains` caps simultaneous grains (at most 64 here).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GrainSin {
    grains: [GrainSinG; MAX_GRAINS],
    num_active: u32,
    num_channels: u32,
    max_grains: u32,
    prev_trig: f32,
    trig_audio: u32,
    _pad: u32,
}

impl GrainSin {
    const TRIG: usize = 0;
    const DUR: usize = 1;
    const FREQ: usize = 2;
    const PAN: usize = 3;
    const ENVBUF: usize = 4;

    /// Spawn a grain at output offset `off`, reading its parameters at that sample in scsynth's
    /// order, and render it for the rest of the block.
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        &mut self,
        ins: &Inputs<'_>,
        demand: &mut DemandAccess<'_>,
        world: &mut DemandWorld<'_, '_>,
        outs: &mut Outputs<'_>,
        block: usize,
        off: usize,
        table: &[f32],
        sample_rate: f64,
    ) {
        if self.num_active as usize + 1 >= self.max_grains as usize {
            return; // too many grains
        }
        let num_out = self.num_channels as usize;
        let win_type = demand_next(ins, demand, world, Self::ENVBUF, off + 1);
        if !grain_win(world.buffers, win_type) {
            return;
        }
        let mut at = |i| demand_next(ins, demand, world, i, off + 1);
        let freq = at(Self::FREQ);
        let (len, counter) = grain_len(at(Self::DUR), sample_rate);
        let pan = at(Self::PAN);
        let win = env_buffer(world.buffers, win_type);
        let (b1, y1, y2, win_pos, win_inc) = init_window(win_type, len, win);
        let (chan, pan1, pan2) = grain_pan(pan, num_out, 1.0);
        let mut grain = GrainSinG {
            b1,
            y1,
            y2,
            win_pos,
            win_inc,
            phase: 0.0,
            inc: freq as f64 / sample_rate,
            counter,
            chan: chan as i32,
            pan1,
            pan2,
            win_type,
            _pad: 0,
        };
        let finished = grain.render(outs, block, off, table, win, num_out);
        if !finished {
            self.grains[self.num_active as usize] = grain;
            self.num_active += 1;
        }
    }
}

impl Unit for GrainSin {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let num_out = self.num_channels as usize;
        let block = ctx.outs.audio(0).len();
        for ch in 0..num_out {
            ctx.outs.audio(ch).fill(0.0);
        }
        let sample_rate = ctx.own.sample_rate;
        let table = ctx.wavetables.sine();
        let ins = ctx.ins;
        let (outs, demand, mut world) = demand_parts(ctx);

        // Advance every active grain from the block start, each with its own window; remove finished
        // grains by swapping the last active grain into the vacated slot.
        let mut k = 0;
        while k < self.num_active as usize {
            let Some(win) = active_window(world.buffers, self.grains[k].win_type) else {
                break;
            };
            let finished = self.grains[k].render(outs, block, 0, table, win, num_out);
            if finished {
                self.num_active -= 1;
                self.grains[k] = self.grains[self.num_active as usize];
            } else {
                k += 1;
            }
        }

        // Scan the trigger for rising edges and spawn a grain at each.
        let trig_audio = self.trig_audio != 0;
        let audio = if trig_audio {
            ins.audio(Self::TRIG)
        } else {
            &[]
        };
        self.prev_trig = scan_triggers(
            trig_audio,
            self.prev_trig,
            ins.control(Self::TRIG),
            audio,
            |off| {
                self.spawn(
                    &ins,
                    demand,
                    &mut world,
                    outs,
                    block,
                    off,
                    table,
                    sample_rate,
                );
            },
        );
        DoneAction::Nothing
    }
}

/// Constructor for [`GrainSin`].
pub struct GrainSinCtor;

impl UnitDef for GrainSinCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 6 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(GrainSin {
            grains: [GrainSinG::zeroed(); MAX_GRAINS],
            num_active: 0,
            num_channels: ctx.num_outputs.max(1) as u32,
            max_grains: max_grains(ctx, 5),
            prev_trig: 0.0,
            trig_audio: trig_is_audio(ctx),
            _pad: 0,
        }))
    }
}

/// The `maxGrains` input (index `i`) clamped to `1..=MAX_GRAINS`, or the cap if it is not constant.
fn max_grains(ctx: &BuildContext<'_>, i: usize) -> u32 {
    ctx.const_input(i)
        .map(|m| (m as usize).clamp(1, MAX_GRAINS))
        .unwrap_or(MAX_GRAINS) as u32
}

/// Whether the trigger input (index 0) is audio-rate.
fn trig_is_audio(ctx: &BuildContext<'_>) -> u32 {
    (ctx.input_rates.first() == Some(&Rate::Audio)) as u32
}

/// One grain of [`GrainFM`]: a windowed FM carrier/modulator pair.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GrainFMG {
    b1: f64,
    y1: f64,
    y2: f64,
    win_pos: f64,
    win_inc: f64,
    cphase: f64,
    mphase: f64,
    minc: f64,
    counter: i32,
    chan: i32,
    carbase: f32,
    deviation: f32,
    pan1: f32,
    pan2: f32,
    win_type: f32,
    _pad: u32,
}

impl GrainFMG {
    #[allow(clippy::too_many_arguments)]
    fn render(
        &mut self,
        outs: &mut Outputs<'_>,
        block: usize,
        off: usize,
        table: &[f32],
        win: Option<&[f32]>,
        num_out: usize,
        sample_dur: f64,
    ) -> bool {
        let n = (block - off).min(self.counter.max(0) as usize);
        let chan = self.chan as usize;
        let (ch1, mut ch2) = pan_channels(outs, chan, num_out);
        for j in off..off + n {
            let thismod = lookup_cycle(table, self.mphase as f32) as f64 * self.deviation as f64;
            let carrier = lookup_cycle(table, self.cphase as f32);
            let amp = window_amp(
                self.win_type,
                self.b1,
                &mut self.y1,
                &mut self.y2,
                &mut self.win_pos,
                self.win_inc,
                win,
            );
            pan_out(ch1, &mut ch2, j, amp * carrier, self.pan1, self.pan2);
            let cp = self.cphase + (self.carbase as f64 + thismod) * sample_dur;
            self.cphase = cp - math::floor(cp);
            let mp = self.mphase + self.minc;
            self.mphase = mp - math::floor(mp);
            self.counter -= 1;
        }
        self.counter <= 0
    }
}

/// `GrainFM.ar(numChannels, trigger, dur, carfreq, modfreq, index, pan, envbufnum, maxGrains)`: FM
/// granular synthesis - each grain is a sine carrier at `carfreq` frequency-modulated by a sine at
/// `modfreq` with modulation `index` (peak deviation `index * modfreq` Hz), windowed and panned like
/// [`GrainSin`].
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GrainFM {
    grains: [GrainFMG; MAX_GRAINS],
    num_active: u32,
    num_channels: u32,
    max_grains: u32,
    prev_trig: f32,
    trig_audio: u32,
    _pad: u32,
}

impl GrainFM {
    const TRIG: usize = 0;
    const DUR: usize = 1;
    const CARFREQ: usize = 2;
    const MODFREQ: usize = 3;
    const INDEX: usize = 4;
    const PAN: usize = 5;
    const ENVBUF: usize = 6;

    #[allow(clippy::too_many_arguments)]
    fn spawn(
        &mut self,
        ins: &Inputs<'_>,
        demand: &mut DemandAccess<'_>,
        world: &mut DemandWorld<'_, '_>,
        outs: &mut Outputs<'_>,
        block: usize,
        off: usize,
        table: &[f32],
        sample_rate: f64,
    ) {
        if self.num_active as usize + 1 >= self.max_grains as usize {
            return;
        }
        let num_out = self.num_channels as usize;
        let win_type = demand_next(ins, demand, world, Self::ENVBUF, off + 1);
        if !grain_win(world.buffers, win_type) {
            return;
        }
        let mut at = |i| demand_next(ins, demand, world, i, off + 1);
        let (len, counter) = grain_len(at(Self::DUR), sample_rate);
        let carfreq = at(Self::CARFREQ);
        let modfreq = at(Self::MODFREQ);
        let index = at(Self::INDEX);
        let pan = at(Self::PAN);
        let win = env_buffer(world.buffers, win_type);
        let (b1, y1, y2, win_pos, win_inc) = init_window(win_type, len, win);
        let (chan, pan1, pan2) = grain_pan(pan, num_out, 1.0);
        let sample_dur = 1.0 / sample_rate;
        let mut grain = GrainFMG {
            b1,
            y1,
            y2,
            win_pos,
            win_inc,
            cphase: 0.0,
            mphase: 0.0,
            minc: modfreq as f64 * sample_dur,
            counter,
            chan: chan as i32,
            carbase: carfreq,
            deviation: index * modfreq,
            pan1,
            pan2,
            win_type,
            _pad: 0,
        };
        if !grain.render(outs, block, off, table, win, num_out, sample_dur) {
            self.grains[self.num_active as usize] = grain;
            self.num_active += 1;
        }
    }
}

impl Unit for GrainFM {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let num_out = self.num_channels as usize;
        let block = ctx.outs.audio(0).len();
        for ch in 0..num_out {
            ctx.outs.audio(ch).fill(0.0);
        }
        let sample_rate = ctx.own.sample_rate;
        let sample_dur = ctx.own.sample_dur;
        let table = ctx.wavetables.sine();
        let ins = ctx.ins;
        let (outs, demand, mut world) = demand_parts(ctx);

        let mut k = 0;
        while k < self.num_active as usize {
            let Some(win) = active_window(world.buffers, self.grains[k].win_type) else {
                break;
            };
            if self.grains[k].render(outs, block, 0, table, win, num_out, sample_dur) {
                self.num_active -= 1;
                self.grains[k] = self.grains[self.num_active as usize];
            } else {
                k += 1;
            }
        }

        let trig_audio = self.trig_audio != 0;
        let audio = if trig_audio {
            ins.audio(Self::TRIG)
        } else {
            &[]
        };
        self.prev_trig = scan_triggers(
            trig_audio,
            self.prev_trig,
            ins.control(Self::TRIG),
            audio,
            |off| {
                self.spawn(
                    &ins,
                    demand,
                    &mut world,
                    outs,
                    block,
                    off,
                    table,
                    sample_rate,
                );
            },
        );
        DoneAction::Nothing
    }
}

/// Constructor for [`GrainFM`].
pub struct GrainFMCtor;

impl UnitDef for GrainFMCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 8 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(GrainFM {
            grains: [GrainFMG::zeroed(); MAX_GRAINS],
            num_active: 0,
            num_channels: ctx.num_outputs.max(1) as u32,
            max_grains: max_grains(ctx, 7),
            prev_trig: 0.0,
            trig_audio: trig_is_audio(ctx),
            _pad: 0,
        }))
    }
}

/// One grain of [`GrainIn`]: a window applied to the live input.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GrainInG {
    b1: f64,
    y1: f64,
    y2: f64,
    win_pos: f64,
    win_inc: f64,
    counter: i32,
    chan: i32,
    pan1: f32,
    pan2: f32,
    win_type: f32,
    _pad: u32,
}

impl GrainInG {
    fn render(
        &mut self,
        outs: &mut Outputs<'_>,
        block: usize,
        off: usize,
        win: Option<&[f32]>,
        num_out: usize,
        input: &[f32],
    ) -> bool {
        let n = (block - off).min(self.counter.max(0) as usize);
        let chan = self.chan as usize;
        let (ch1, mut ch2) = pan_channels(outs, chan, num_out);
        for j in off..off + n {
            let x = input.get(j).copied().unwrap_or(0.0);
            let amp = window_amp(
                self.win_type,
                self.b1,
                &mut self.y1,
                &mut self.y2,
                &mut self.win_pos,
                self.win_inc,
                win,
            );
            pan_out(ch1, &mut ch2, j, amp * x, self.pan1, self.pan2);
            self.counter -= 1;
        }
        self.counter <= 0
    }
}

/// `GrainIn.ar(numChannels, trigger, dur, in, pan, envbufnum, maxGrains)`: grains that window the live
/// input signal `in` - a rising trigger starts a `dur`-long window over `in`, panned across the
/// outputs. Overlapping grains sum windowed copies of the same input.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GrainIn {
    grains: [GrainInG; MAX_GRAINS],
    num_active: u32,
    num_channels: u32,
    max_grains: u32,
    prev_trig: f32,
    trig_audio: u32,
    _pad: u32,
}

impl GrainIn {
    const TRIG: usize = 0;
    const DUR: usize = 1;
    const IN: usize = 2;
    const PAN: usize = 3;
    const ENVBUF: usize = 4;

    #[allow(clippy::too_many_arguments)]
    fn spawn(
        &mut self,
        ins: &Inputs<'_>,
        demand: &mut DemandAccess<'_>,
        world: &mut DemandWorld<'_, '_>,
        outs: &mut Outputs<'_>,
        block: usize,
        off: usize,
        input: &[f32],
        sample_rate: f64,
    ) {
        if self.num_active as usize + 1 >= self.max_grains as usize {
            return;
        }
        let num_out = self.num_channels as usize;
        let win_type = demand_next(ins, demand, world, Self::ENVBUF, off + 1);
        if !grain_win(world.buffers, win_type) {
            return;
        }
        let mut at = |i| demand_next(ins, demand, world, i, off + 1);
        let (len, counter) = grain_len(at(Self::DUR), sample_rate);
        let pan = at(Self::PAN);
        let win = env_buffer(world.buffers, win_type);
        let (b1, y1, y2, win_pos, win_inc) = init_window(win_type, len, win);
        let (chan, pan1, pan2) = grain_pan(pan, num_out, 1.0);
        let mut grain = GrainInG {
            b1,
            y1,
            y2,
            win_pos,
            win_inc,
            counter,
            chan: chan as i32,
            pan1,
            pan2,
            win_type,
            _pad: 0,
        };
        if !grain.render(outs, block, off, win, num_out, input) {
            self.grains[self.num_active as usize] = grain;
            self.num_active += 1;
        }
    }
}

impl Unit for GrainIn {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let num_out = self.num_channels as usize;
        let block = ctx.outs.audio(0).len();
        for ch in 0..num_out {
            ctx.outs.audio(ch).fill(0.0);
        }
        let sample_rate = ctx.own.sample_rate;
        let ins = ctx.ins;
        let input = ins.audio(Self::IN);
        let (outs, demand, mut world) = demand_parts(ctx);

        let mut k = 0;
        while k < self.num_active as usize {
            let Some(win) = active_window(world.buffers, self.grains[k].win_type) else {
                break;
            };
            if self.grains[k].render(outs, block, 0, win, num_out, input) {
                self.num_active -= 1;
                self.grains[k] = self.grains[self.num_active as usize];
            } else {
                k += 1;
            }
        }

        let trig_audio = self.trig_audio != 0;
        let audio = if trig_audio {
            ins.audio(Self::TRIG)
        } else {
            &[]
        };
        self.prev_trig = scan_triggers(
            trig_audio,
            self.prev_trig,
            ins.control(Self::TRIG),
            audio,
            |off| {
                self.spawn(
                    &ins,
                    demand,
                    &mut world,
                    outs,
                    block,
                    off,
                    input,
                    sample_rate,
                );
            },
        );
        DoneAction::Nothing
    }
}

/// Constructor for [`GrainIn`].
pub struct GrainInCtor;

impl UnitDef for GrainInCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 6 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(GrainIn {
            grains: [GrainInG::zeroed(); MAX_GRAINS],
            num_active: 0,
            num_channels: ctx.num_outputs.max(1) as u32,
            max_grains: max_grains(ctx, 5),
            prev_trig: 0.0,
            trig_audio: trig_is_audio(ctx),
            _pad: 0,
        }))
    }
}

/// One grain of [`GrainBuf`]: a windowed buffer read.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GrainBufG {
    b1: f64,
    y1: f64,
    y2: f64,
    win_pos: f64,
    win_inc: f64,
    phase: f64,
    rate: f64,
    counter: i32,
    chan: i32,
    bufnum: i32,
    interp: i32,
    pan1: f32,
    pan2: f32,
    win_type: f32,
    _pad: u32,
}

impl GrainBufG {
    /// Render this grain from output sample `off` to the end of the block (or of the grain) from
    /// the mono `snd`, counting it down. Each sample keeps the phase `sc_gloop` wraps for its read
    /// (`GRAIN_BUF_LOOP_BODY_*_MONO`, GrainUGens.cpp:957-1006).
    fn render(
        &mut self,
        outs: &mut Outputs<'_>,
        block: usize,
        off: usize,
        snd: &[f32],
        win: Option<&[f32]>,
        num_out: usize,
    ) {
        let n = (block - off).min(self.counter.max(0) as usize);
        let chan = self.chan as usize;
        let (ch1, mut ch2) = pan_channels(outs, chan, num_out);
        for j in off..off + n {
            self.phase = sc_gloop(self.phase, snd.len() as f64);
            let sample = grain_read(snd, 1, self.phase, self.interp, 0);
            let amp = window_amp(
                self.win_type,
                self.b1,
                &mut self.y1,
                &mut self.y2,
                &mut self.win_pos,
                self.win_inc,
                win,
            );
            pan_out(ch1, &mut ch2, j, amp * sample, self.pan1, self.pan2);
            self.phase += self.rate;
            self.counter -= 1;
        }
    }
}

/// `GrainBuf.ar(numChannels, trigger, dur, sndbuf, rate, pos, interp, pan, envbufnum, maxGrains)`:
/// granular playback from a mono buffer. Each grain reads `sndbuf` from normalised start `pos` at
/// `rate` (pitch), interpolated per `interp` (1 none / 2 linear / 4 cubic), windowed and panned.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GrainBuf {
    grains: [GrainBufG; MAX_GRAINS],
    num_active: u32,
    num_channels: u32,
    max_grains: u32,
    prev_trig: f32,
    trig_audio: u32,
    _pad: u32,
}

impl GrainBuf {
    const TRIG: usize = 0;
    const DUR: usize = 1;
    const SNDBUF: usize = 2;
    const RATE: usize = 3;
    const POS: usize = 4;
    const INTERP: usize = 5;
    const PAN: usize = 6;
    const ENVBUF: usize = 7;

    #[allow(clippy::too_many_arguments)]
    fn spawn(
        &mut self,
        ins: &Inputs<'_>,
        demand: &mut DemandAccess<'_>,
        world: &mut DemandWorld<'_, '_>,
        outs: &mut Outputs<'_>,
        block: usize,
        off: usize,
        sample_rate: f64,
    ) {
        if self.num_active as usize + 1 >= self.max_grains as usize {
            return;
        }
        let num_out = self.num_channels as usize;
        let win_type = demand_next(ins, demand, world, Self::ENVBUF, off + 1);
        if !grain_win(world.buffers, win_type) {
            return;
        }
        // The slot is taken before the buffer and the start are checked, so a rejected grain keeps
        // the slot's earlier grain, with this bufnum and rate, while its counter is positive
        // (GrainUGens.cpp:1135-1153). `(int32)` of a NaN or out-of-range bufnum is undefined
        // behaviour in scsynth; plyphon takes x86's `INT_MIN` (buffer 0), here and for `interp`.
        let slot = self.num_active as usize;
        self.num_active += 1;
        let bufnum = cvtt(demand_next(ins, demand, world, Self::SNDBUF, off + 1));
        self.grains[slot].bufnum = bufnum;
        let Some((buf_frames, buf_sr)) = Self::buffer(world.buffers, world.local_bufs, bufnum)
            .map(|b| (b.num_frames(), b.sample_rate()))
        else {
            self.cleanup(slot);
            return;
        };
        let mut at = |i| demand_next(ins, demand, world, i, off + 1);
        // `bufSampleRate`, `bufRateScale` and both products are floats (:1144-1149).
        let buf_rate_scale = (buf_sr as f32 as f64 * (1.0 / sample_rate)) as f32;
        let rate = (at(Self::RATE) * buf_rate_scale) as f64;
        self.grains[slot].rate = rate;
        let phase = (at(Self::POS) * buf_frames as f32) as f64;
        if !phase.is_finite() {
            self.cleanup(slot);
            return;
        }
        let (len, counter) = grain_len(at(Self::DUR), sample_rate);
        let interp = cvtt(at(Self::INTERP));
        let pan = at(Self::PAN);
        let (buffers, local) = (&*world.buffers, &*world.local_bufs);
        let win = env_buffer(buffers, win_type);
        let (b1, y1, y2, win_pos, win_inc) = init_window(win_type, len, win);
        let (chan, pan1, pan2) = grain_pan(pan, num_out, 1.0);
        self.grains[slot] = GrainBufG {
            b1,
            y1,
            y2,
            win_pos,
            win_inc,
            phase,
            rate,
            counter,
            chan: chan as i32,
            bufnum,
            interp,
            pan1,
            pan2,
            win_type,
            _pad: 0,
        };
        let snd = Self::buffer(buffers, local, bufnum).map_or(&[][..], |b| b.data());
        self.grains[slot].render(outs, block, off, snd, win, num_out);
        self.cleanup(slot);
    }

    /// The mono buffer `bufnum` names, as `GRAIN_BUF` (GrainUGens.cpp:178-200) finds it: its
    /// unsigned compare sends a negative number past the local buffers, to buffer 0.
    fn buffer<'a>(
        buffers: &'a BufferTable,
        local: &'a LocalBufs<'_>,
        bufnum: i32,
    ) -> Option<BufView<'a>> {
        buffer_at(buffers, local, bufnum as u32 as usize).filter(|b| b.num_channels() == 1)
    }

    /// `GrainBuf_grain_cleanup` (GrainUGens.cpp:1062-1068): remove grain `k` if its counter has run
    /// out, swapping the last active grain into its slot.
    fn cleanup(&mut self, k: usize) -> bool {
        if self.grains[k].counter > 0 {
            return false;
        }
        self.num_active -= 1;
        self.grains[k] = self.grains[self.num_active as usize];
        true
    }
}

impl Unit for GrainBuf {
    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let num_out = self.num_channels as usize;
        let block = ctx.outs.audio(0).len();
        for ch in 0..num_out {
            ctx.outs.audio(ch).fill(0.0);
        }
        let sample_rate = ctx.own.sample_rate;
        let ins = ctx.ins;
        let (outs, demand, mut world) = demand_parts(ctx);

        // A grain on a missing or non-mono buffer only counts down (GrainUGens.cpp:1081-1085). A
        // grain is removed on the block after it ends: the cleanup reads its counter before
        // `SAVE_GRAIN_AMP_PARAMS` counts it down (:1108-1114).
        let mut k = 0;
        while k < self.num_active as usize {
            let (buffers, local) = (&*world.buffers, &*world.local_bufs);
            let Some(snd) = Self::buffer(buffers, local, self.grains[k].bufnum) else {
                self.grains[k].counter -= block as i32;
                k += !self.cleanup(k) as usize;
                continue;
            };
            let Some(win) = active_window(buffers, self.grains[k].win_type) else {
                break;
            };
            if !self.cleanup(k) {
                self.grains[k].render(outs, block, 0, snd.data(), win, num_out);
                k += 1;
            }
        }

        let trig_audio = self.trig_audio != 0;
        let audio = if trig_audio {
            ins.audio(Self::TRIG)
        } else {
            &[]
        };
        self.prev_trig = scan_triggers(
            trig_audio,
            self.prev_trig,
            ins.control(Self::TRIG),
            audio,
            |off| {
                self.spawn(&ins, demand, &mut world, outs, block, off, sample_rate);
            },
        );
        DoneAction::Nothing
    }
}

/// Constructor for [`GrainBuf`].
pub struct GrainBufCtor;

impl UnitDef for GrainBufCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 9 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(GrainBuf {
            grains: [GrainBufG::zeroed(); MAX_GRAINS],
            num_active: 0,
            num_channels: ctx.num_outputs.max(1) as u32,
            max_grains: max_grains(ctx, 8),
            prev_trig: 0.0,
            trig_audio: trig_is_audio(ctx),
            _pad: 0,
        }))
    }
}

/// One grain of [`TGrains`]: a windowed buffer read whose gains already fold in the grain amplitude.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TGrainG {
    phase: f64,
    rate: f64,
    b1: f64,
    y1: f64,
    y2: f64,
    pan1: f32,
    pan2: f32,
    counter: i32,
    bufnum: i32,
    chan: i32,
    interp: i32,
}

impl TGrainG {
    /// Render this grain from output sample `off` to the end of the block (or of the grain) from
    /// the mono `snd`, counting it down; `true` once it has ended. Each sample keeps the phase
    /// `sc_gloop` wraps for its read (`GRAIN_LOOP_BODY_*`, DelayUGens.cpp:5327-5392).
    fn render(
        &mut self,
        outs: &mut Outputs<'_>,
        block: usize,
        off: usize,
        snd: &[f32],
        num_out: usize,
    ) -> bool {
        let n = (block - off).min(self.counter.max(0) as usize);
        let chan = self.chan as usize;
        let (ch1, mut ch2) = pan_channels(outs, chan, num_out);
        // `GRAIN_LOOP_BODY_1` adds `outval * pan2` to `out[chan2]` even on one output, where it is
        // `out[0]` (:5388).
        let twice = num_out == 1 && self.interp < 2;
        for j in off..off + n {
            self.phase = sc_gloop(self.phase, snd.len() as f64);
            let sample = grain_read(snd, 1, self.phase, self.interp, 0);
            let outval = default_window_amp(self.b1, &mut self.y1, &mut self.y2) * sample;
            pan_out(ch1, &mut ch2, j, outval, self.pan1, self.pan2);
            if twice {
                ch1[j] += outval * self.pan2;
            }
            self.phase += self.rate;
            self.counter -= 1;
        }
        self.counter <= 0
    }
}

/// `TGrains.ar(numChannels, trigger, bufnum, rate, centerPos, dur, pan, amp, interp)`: triggered buffer
/// grains centred on `centerPos` (seconds). Like [`GrainBuf`] but always using the default `sin²`
/// window, with an explicit `amp` folded into the pan gains and the grain centred (not started) on the
/// position.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct TGrains {
    grains: [TGrainG; MAX_GRAINS],
    num_active: u32,
    num_channels: u32,
    prev_trig: f32,
    trig_audio: u32,
}

impl TGrains {
    const TRIG: usize = 0;
    const BUFNUM: usize = 1;
    const RATE: usize = 2;
    const CENTER: usize = 3;
    const DUR: usize = 4;
    const PAN: usize = 5;
    const AMP: usize = 6;
    const INTERP: usize = 7;

    /// The mono buffer `bufnum` names, as `GRAIN_BUF` (DelayUGens.cpp:5283-5301) finds it: world or
    /// graph-local, with no fallback to buffer 0.
    fn buffer<'a>(
        buffers: &'a BufferTable,
        local: &'a LocalBufs<'_>,
        bufnum: u32,
    ) -> Option<BufView<'a>> {
        let buf = buffer_lookup(buffers, local, bufnum as usize)?;
        (buf.num_channels() == 1).then_some(buf)
    }

    /// Start a grain at `off`, reading its inputs at that sample in scsynth's order. `false` when
    /// `GRAIN_BUF` rejects the buffer.
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        &mut self,
        ins: &Inputs<'_>,
        demand: &mut DemandAccess<'_>,
        world: &mut DemandWorld<'_, '_>,
        outs: &mut Outputs<'_>,
        block: usize,
        off: usize,
        sample_rate: f64,
    ) -> bool {
        let num_out = self.num_channels as usize;
        // scsynth's `(uint32)` of a negative, NaN or out-of-range number is undefined behaviour;
        // plyphon follows x86 (DelayUGens.cpp:5477), where 2^32 + 512 is buffer 512.
        let bufnum = uint32(demand_next(ins, demand, world, Self::BUFNUM, off + 1));
        let Some(buf_sr) =
            Self::buffer(world.buffers, world.local_bufs, bufnum).map(|b| b.sample_rate())
        else {
            return false;
        };
        let mut at = |i| demand_next(ins, demand, world, i, off + 1);
        let counter = grain_counter(at(Self::DUR), sample_rate);
        let rate_in = at(Self::RATE);
        let center = at(Self::CENTER);
        let pan = at(Self::PAN);
        let amp = at(Self::AMP);
        // `(int)` of a NaN or out-of-range `interp` is undefined behaviour in scsynth; plyphon
        // takes x86's `INT_MIN`, no interpolation (:5500).
        let interp = cvtt(at(Self::INTERP));
        // `bufSampleRate`, `bufRateScale` and `centerPhase` are floats (DelayUGens.cpp:5483-5495).
        let buf_sr = buf_sr as f32;
        let rate = (rate_in * (buf_sr as f64 * (1.0 / sample_rate)) as f32) as f64;
        // The grain is centred on `centerPos` seconds, so it starts half a grain before it.
        let phase = (center * buf_sr) as f64 - 0.5 * counter as f64 * rate;
        let (chan, pan1, pan2) = grain_pan(pan, num_out, amp);
        let w = core::f64::consts::PI / counter as f64;
        let mut grain = TGrainG {
            phase,
            rate,
            b1: 2.0 * math::cos(w),
            y1: math::sin(w),
            y2: 0.0,
            pan1,
            pan2,
            counter,
            bufnum: bufnum as i32,
            chan: chan as i32,
            interp,
        };
        let snd =
            Self::buffer(world.buffers, world.local_bufs, bufnum).map_or(&[][..], |b| b.data());
        if !grain.render(outs, block, off, snd, num_out) {
            self.grains[self.num_active as usize] = grain;
            self.num_active += 1;
        }
        true
    }
}

impl Unit for TGrains {
    fn init(&mut self, _ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The constructor runs no calc; the output starts at zero.
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let num_out = self.num_channels as usize;
        let block = ctx.outs.audio(0).len();
        for ch in 0..num_out {
            ctx.outs.audio(ch).fill(0.0);
        }
        let sample_rate = ctx.own.sample_rate;
        let ins = ctx.ins;
        let (outs, demand, mut world) = demand_parts(ctx);

        // A grain whose buffer is no longer mono holds where it is (DelayUGens.cpp:5414-5417).
        let mut k = 0;
        while k < self.num_active as usize {
            let bufnum = self.grains[k].bufnum as u32;
            let buf = Self::buffer(world.buffers, world.local_bufs, bufnum);
            if buf.is_some_and(|b| self.grains[k].render(outs, block, 0, b.data(), num_out)) {
                self.num_active -= 1;
                self.grains[k] = self.grains[self.num_active as usize];
            } else {
                k += 1;
            }
        }

        // An audio-rate trigger is read per sample, any other once (`trigSamples`). At the cap the
        // scan stops, and a rejected buffer's `continue` skips `prevtrig = trig` (:5475-5481).
        let trig_k = [ins.control(Self::TRIG)];
        let trigs = if self.trig_audio != 0 {
            ins.audio(Self::TRIG)
        } else {
            &trig_k
        };
        let mut prev = self.prev_trig;
        for (off, &trig) in trigs.iter().enumerate() {
            if trig > 0.0 && prev <= 0.0 {
                if self.num_active as usize + 1 >= MAX_GRAINS {
                    break;
                }
                if !self.spawn(&ins, demand, &mut world, outs, block, off, sample_rate) {
                    continue;
                }
            }
            prev = trig;
        }
        self.prev_trig = prev;
        DoneAction::Nothing
    }
}

/// Constructor for [`TGrains`].
pub struct TGrainsCtor;

impl UnitDef for TGrainsCtor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 8 {
            return Err(BuildError::WrongInputCount);
        }
        Ok(unit_spec(TGrains {
            grains: [TGrainG::zeroed(); MAX_GRAINS],
            num_active: 0,
            num_channels: ctx.num_outputs.max(1) as u32,
            prev_trig: 0.0,
            trig_audio: trig_is_audio(ctx),
        }))
    }
}

/// One grain of [`Warp1`]: a windowed buffer read written straight to its channel's output (no pan -
/// each `Warp1` channel is its own grain cloud).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WarpG {
    phase: f64,
    rate: f64,
    win_pos: f64,
    win_inc: f64,
    b1: f64,
    y1: f64,
    y2: f64,
    counter: i32,
    interp: i32,
    win_type: f32,
    cur_amp: f32,
}

impl WarpG {
    /// Render this grain into its output `out` from sample `off`, reading channel `chan` of the
    /// `channels`-channel `snd`; returns `true` once the grain is finished. Its first sample takes
    /// the amp the last block left (`curamp`, GrainUGens.cpp:454-475). `round` is the spawn block's
    /// float `phase` (:1403-1404), the identity otherwise.
    #[allow(clippy::too_many_arguments)]
    fn render(
        &mut self,
        out: &mut [f32],
        off: usize,
        snd: &[f32],
        channels: usize,
        chan: usize,
        win: Option<&[f32]>,
        round: fn(f64) -> f64,
    ) -> bool {
        let n = (out.len() - off).min(self.counter.max(0) as usize);
        let frames = (snd.len() / channels) as f64;
        let mut amp = self.cur_amp;
        for o in &mut out[off..off + n] {
            self.phase = round(sc_gloop(self.phase, frames));
            *o += amp * grain_read(snd, channels, self.phase, self.interp, chan);
            amp = next_window_amp(
                self.win_type,
                self.b1,
                &mut self.y1,
                &mut self.y2,
                &mut self.win_pos,
                self.win_inc,
                win,
            );
            self.phase = round(self.phase + self.rate);
            self.counter -= 1;
        }
        self.cur_amp = amp;
        self.counter <= 0
    }
}

/// scsynth's `sc_gloop` (GrainUGens.cpp:162-176, DelayUGens.cpp:5311-5325): `x` wrapped into
/// `[0, hi)`.
fn sc_gloop(mut x: f64, hi: f64) -> f64 {
    if x >= hi {
        x -= hi;
        if x < hi {
            return x;
        }
    } else if x < 0.0 {
        x += hi;
        if x >= 0.0 {
            return x;
        }
    } else {
        return x;
    }
    x - hi * math::floor(x / hi)
}

/// `Warp1`'s read of channel `chan` of the `channels`-channel `snd` at the wrapped `phase`
/// (`BUF_GRAIN_LOOP_BODY_4_N`/`_2_N`/`_1_N`, GrainUGens.cpp:1249-1294). Without interpolation it
/// reads `bufData[iphase + n]`, a sample past the frame's first. On one channel it is also the
/// mono read of `GrainBuf` and `TGrains`, whose loop bodies index the same way. An index outside
/// the buffer (a phase that is not finite or that `sc_gloop` rounds up to the frame count, or a
/// cubic read of fewer than three frames) is undefined behaviour in scsynth; plyphon reads 0 there.
fn grain_read(snd: &[f32], channels: usize, phase: f64, interp: i32, chan: usize) -> f32 {
    let (ch, samples) = (channels as isize, snd.len() as isize);
    let guard = samples / ch - 2;
    let iphase = cvtt(phase) as isize;
    let at = |i: isize| {
        usize::try_from(i + chan as isize)
            .ok()
            .and_then(|i| snd.get(i))
            .map_or(0.0, |&s| s)
    };
    let frac = (phase - iphase as f64) as f32;
    let i1 = iphase * ch;
    if interp >= 4 {
        let (mut i0, mut i2, mut i3) = (i1 - ch, i1 + ch, i1 + 2 * ch);
        if iphase == 0 {
            i0 += samples;
        } else if iphase == guard {
            i3 -= samples;
        } else if iphase > guard {
            i2 -= samples;
            i3 -= samples;
        }
        cubicinterp(frac, at(i0), at(i1), at(i2), at(i3))
    } else if interp >= 2 {
        let i2 = if iphase > guard {
            i1 + ch - samples
        } else {
            i1 + ch
        };
        lininterp(frac, at(i1), at(i2))
    } else {
        at(iphase)
    }
}

/// `Warp1`'s sound buffer, looked up again after each spawn's demand pulls.
fn warp_snd<'a>(world: &'a DemandWorld<'_, '_>, bufnum: usize) -> &'a [f32] {
    buffer_at(world.buffers, world.local_bufs, bufnum).map_or(&[], |b| b.data())
}

/// `Warp1.ar(numChannels, bufnum, pointer, freqScale, windowSize, envbufnum, overlaps, windowRandRatio,
/// interp)`: a granular time-stretcher/pitch-shifter. It reads `bufnum` from normalised position
/// `pointer` in overlapping windowed grains at pitch `freqScale`, self-triggering every
/// `windowSize/overlaps` seconds (no trigger input). Output channel `n` runs its own grain cloud over
/// channel `n` of the buffer, with independently randomised (`windowRandRatio`) window sizes; a
/// buffer with fewer channels than outputs silences the unit.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Warp1 {
    num_channels: u32,
    /// Active grain count per channel (indices `0..num_channels`).
    num_active: [u32; MAX_WARP_CHANNELS],
    /// Samples until the next grain spawns per channel; seeded to `1` so a grain starts at once.
    next_grain: [i32; MAX_WARP_CHANNELS],
}

impl Warp1 {
    const BUFNUM: usize = 0;
    const POINTER: usize = 1;
    const FREQ_SCALE: usize = 2;
    const WINDOW_SIZE: usize = 3;
    const ENVBUF: usize = 4;
    const OVERLAPS: usize = 5;
    const WINDOW_RAND: usize = 6;
    const INTERP: usize = 7;
}

impl Unit for Warp1 {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        // The constructor runs no calc; the output starts at zero. A spawn can half-set a slot no
        // grain has used, whose fields are indeterminate in scsynth (undefined behaviour); plyphon
        // zeroes the grain banks.
        ctx.aux.cast_mut::<WarpG>().fill(WarpG::zeroed());
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let num_out = self.num_channels as usize;
        let block = ctx.outs.audio(0).len();
        for ch in 0..num_out {
            ctx.outs.audio(ch).fill(0.0);
        }
        let sample_rate = ctx.own.sample_rate;
        let sample_dur = ctx.own.sample_dur;
        let ins = ctx.ins;

        // `GET_BUF` reads a negative number as 0, and `SETUP_OUT` and `CHECK_BUF` stop at a buffer
        // with fewer channels than outputs or without data, done (GrainUGens.cpp:1332-1334). The
        // `(int)` of a NaN or out-of-range number is undefined behaviour in scsynth; plyphon takes
        // x86's `INT_MIN` (buffer 0).
        let fbufnum = ins.control(Self::BUFNUM);
        let bufnum = cvtt(if fbufnum < 0.0 { 0.0 } else { fbufnum }) as u32 as usize;
        let Some((channels, frames, buf_sr)) = buffer_at(ctx.buffers, &ctx.local_bufs, bufnum)
            .filter(|b| b.num_channels() >= num_out)
            .map(|b| (b.num_channels(), b.num_frames(), b.sample_rate()))
        else {
            ctx.done.mark_done();
            return DoneAction::Nothing;
        };
        // `bufSampleRate` and `bufRateScale` are floats (:1386-1387).
        let buf_rate_scale = (buf_sr as f32 as f64 * sample_dur) as f32;

        let grains = ctx.aux.cast_mut::<WarpG>();
        let demand = &mut ctx.demand;
        let mut world = DemandWorld {
            buffers: &mut *ctx.buffers,
            local_bufs: &mut ctx.local_bufs,
            node_id: ctx.node_id,
            node_msgs: &mut ctx.node_msgs,
            buf_counter: ctx.buf_counter,
            rgen: &mut *ctx.rgen,
            fft: ctx.fft,
        };
        for n in 0..num_out {
            let base = n * MAX_GRAINS;
            let bank = &mut grains[base..base + MAX_GRAINS];

            // Render the grains already active on this channel.
            let mut i = 0;
            while i < self.num_active[n] as usize {
                let Some(win) = active_window(world.buffers, bank[i].win_type) else {
                    break;
                };
                let snd = warp_snd(&world, bufnum);
                if bank[i].render(ctx.outs.audio(n), 0, snd, channels, n, win, |p| p) {
                    self.num_active[n] -= 1;
                    bank[i] = bank[self.num_active[n] as usize];
                } else {
                    i += 1;
                }
            }

            // Scan the block for self-triggered spawns, reading the inputs in scsynth's order. The
            // `(int)` casts of NaN or out-of-range floats, and `--nextGrain` past `INT_MIN`, are
            // undefined behaviour in scsynth; plyphon takes x86's `INT_MIN` and wraps.
            let mut next_grain = self.next_grain[n];
            for smp in 0..block {
                next_grain = next_grain.wrapping_sub(1);
                if next_grain != 0 {
                    continue;
                }
                if self.num_active[n] as usize + 1 >= MAX_GRAINS {
                    break;
                }
                let slot = base + self.num_active[n] as usize;
                self.num_active[n] += 1;
                let overlaps = demand_next(&ins, demand, &mut world, Self::OVERLAPS, smp + 1);
                let size = demand_next(&ins, demand, &mut world, Self::WINDOW_SIZE, smp + 1);
                // `counter` is a float (:1394-1396).
                let raw = (size as f64 * sample_rate) as f32 as f64;
                // C++ leaves the order of `frand2() * GRAIN_IN_AT(6)` open; plyphon draws first.
                let draw = world.rgen.next_bipolar() as f64;
                let win_rand = demand_next(&ins, demand, &mut world, Self::WINDOW_RAND, smp + 1);
                let len = math::floor(raw + raw * (draw * win_rand as f64));
                let len = (if 4.0 > len { 4.0 } else { len }) as f32;
                next_grain = cvtt(len / overlaps);

                let mut at = |i| demand_next(&ins, demand, &mut world, i, smp + 1);
                let rate = at(Self::FREQ_SCALE) * buf_rate_scale;
                let phase = at(Self::POINTER) * frames as f32;
                let grain = &mut grains[slot];
                grain.counter = cvtt(len);
                grain.rate = rate as f64;
                grain.interp = cvtt(at(Self::INTERP));
                grain.win_type = cvtt(at(Self::ENVBUF)) as f32;
                // A window past the world's buffers stops the scan, and one without data leaves the
                // grain half set, with the slot's earlier phase and window state (:1409-1415).
                // Reading the window past the world's buffers is undefined behaviour in scsynth;
                // plyphon finds no data there, which stops the active grains at it.
                if grain.win_type >= world.buffers.capacity() as f32 {
                    break;
                }
                let win = env_buffer(world.buffers, grain.win_type);
                if grain.win_type >= 0.0 && win.is_none() {
                    continue;
                }
                let (b1, y1, y2, win_pos, win_inc) = init_window(grain.win_type, len as f64, win);
                (grain.b1, grain.y1, grain.y2) = (b1, y1, y2);
                (grain.win_pos, grain.win_inc, grain.phase) = (win_pos, win_inc, phase as f64);
                grain.cur_amp = match win {
                    None => (y1 * y1) as f32,
                    Some(w) => w.first().map_or(0.0, |&a| a),
                };
                let snd = warp_snd(&world, bufnum);
                let round = |p| p as f32 as f64;
                if grain.render(ctx.outs.audio(n), smp, snd, channels, n, win, round) {
                    self.num_active[n] -= 1;
                }
            }
            self.next_grain[n] = next_grain;
        }
        DoneAction::Nothing
    }
}

/// Constructor for [`Warp1`].
pub struct Warp1Ctor;

impl UnitDef for Warp1Ctor {
    fn build(&self, ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        if ctx.input_rates.len() < 8 {
            return Err(BuildError::WrongInputCount);
        }
        let num_channels = ctx.num_outputs.max(1);
        if num_channels > MAX_WARP_CHANNELS {
            return Err(BuildError::TooManyOutputs {
                needed: num_channels,
                limit: MAX_WARP_CHANNELS,
            });
        }
        let aux_bytes = num_channels * MAX_GRAINS * core::mem::size_of::<WarpG>();
        Ok(unit_spec_aux(
            Warp1 {
                num_channels: num_channels as u32,
                num_active: [0; MAX_WARP_CHANNELS],
                next_grain: [1; MAX_WARP_CHANNELS],
            },
            aux_bytes,
            core::mem::align_of::<WarpG>(),
        ))
    }
}
