//! scsynth's argument reader, `sc_msg_iter`, and the node control commands that walk it.

use alloc::string::String;
use alloc::vec::Vec;

use rosc::{OscMessage, OscPacket, OscType};

use crate::{OscError, string_bus};

/// A message's arguments encoded as OSC, from their type tags (`,`) to their end.
pub(crate) fn data(args: &[OscType]) -> Vec<u8> {
    let message = OscMessage {
        addr: String::new(),
        args: args.to_vec(),
    };
    let mut bytes = rosc::encoder::encode(&OscPacket::Message(message)).unwrap_or_default();
    // The empty address.
    bytes.drain(..4.min(bytes.len()));
    bytes
}

/// Reads arguments as scsynth's `sc_msg_iter` does (sc_msg_iter.h:91-367): a read never fails, a
/// missing argument reads its default, and an argument of another type reads as that type's bytes
/// would, the tags and data positions moving apart as in scsynth.
///
/// Reading a tag or data past the message is undefined behaviour in scsynth; plyphon ends the
/// message there.
pub(crate) struct MsgIter<'a> {
    /// The arguments, from their type tags.
    data: &'a [u8],
    /// The data read position (`rdpos`).
    pos: usize,
    /// The arguments read so far (`count`): the next tag is `tags[count]`.
    pub count: usize,
}

impl<'a> MsgIter<'a> {
    /// Read `data`, from [`data`].
    pub fn new(data: &'a [u8]) -> Self {
        let mut msg = MsgIter {
            data,
            pos: 0,
            count: 0,
        };
        msg.pos = msg.string_end().unwrap_or(data.len());
        msg
    }

    /// The bytes left to read (`remain()`).
    pub fn remain(&self) -> usize {
        self.data.len() - self.pos
    }

    /// The next tag (`nextTag()`), reading on past the tag string into the data as scsynth does.
    pub fn next_tag(&self) -> u8 {
        self.tag().unwrap_or(0)
    }

    /// How far the reader has come, to tell a loop that makes no progress.
    pub fn at(&self) -> (usize, usize) {
        (self.count, self.pos)
    }

    /// End the message.
    pub fn stop(&mut self) {
        self.pos = self.data.len();
    }

    /// `geti()`: an `int`, a truncated `float`, or 0.
    pub fn geti(&mut self) -> i32 {
        if self.remain() == 0 {
            return 0;
        }
        let value = match self.tag() {
            Some(b'i') => self.read().map_or(0, i32::from_be_bytes),
            // `(int32)` of a NaN or out-of-range float is undefined behaviour; x86 gives `INT_MIN`.
            Some(b'f') => self.read().map_or(0, |b| cvtt(f32::from_be_bytes(b))),
            Some(b's') => {
                self.skip_string();
                0
            }
            Some(b'b') => {
                self.skip_blob();
                0
            }
            Some(_) => 0,
            None => return self.past_end(0),
        };
        self.count += 1;
        value
    }

    /// `getf()`: a `float`, `double` or `int` as a float, or 0.
    pub fn getf(&mut self) -> f32 {
        if self.remain() == 0 {
            return 0.0;
        }
        let value = match self.tag() {
            Some(b'f') => self.read().map_or(0.0, f32::from_be_bytes),
            Some(b'd') => self.read().map_or(0.0, |b| f64::from_be_bytes(b) as f32),
            Some(b'i') => self.read().map_or(0.0, |b| i32::from_be_bytes(b) as f32),
            Some(b's') => {
                self.skip_string();
                0.0
            }
            Some(b'b') => {
                self.skip_blob();
                0.0
            }
            Some(_) => 0.0,
            None => return self.past_end(0.0),
        };
        self.count += 1;
        value
    }

    /// `gets()`/`gets4()`: a string up to its terminator, `None` (scsynth's null) for another tag or
    /// at the message's end, which reads no argument.
    pub fn gets(&mut self) -> Option<&'a [u8]> {
        if self.remain() == 0 {
            return None;
        }
        let value = match self.tag() {
            Some(b's') => {
                let start = self.pos;
                self.skip_string();
                let text = &self.data[start..self.pos];
                Some(text.split(|&b| b == 0).next().unwrap_or(text))
            }
            Some(_) => None,
            None => return self.past_end(None),
        };
        self.count += 1;
        value
    }

    fn tag(&self) -> Option<u8> {
        self.data.get(1 + self.count).copied()
    }

    fn past_end<T>(&mut self, value: T) -> T {
        self.stop();
        value
    }

    fn read<const N: usize>(&mut self) -> Option<[u8; N]> {
        let Some(bytes) = self.data.get(self.pos..self.pos + N) else {
            self.stop();
            return None;
        };
        self.pos += N;
        bytes.try_into().ok()
    }

    /// `OSCstrskip`: the end of the padded string at the read position.
    fn string_end(&self) -> Option<usize> {
        let mut end = self.pos;
        while *self.data.get(end + 3)? != 0 {
            end += 4;
        }
        Some(end + 4)
    }

    fn skip_string(&mut self) {
        match self.string_end() {
            Some(end) => self.pos = end,
            None => self.stop(),
        }
    }

    /// `skipb()`, which reads the blob as an argument itself.
    fn skip_blob(&mut self) {
        let len = self.read().map_or(0, u32::from_be_bytes) as usize;
        match self.pos.checked_add(len.next_multiple_of(4)) {
            Some(end) if end <= self.data.len() => self.pos = end,
            _ => self.stop(),
        }
        self.count += 1;
    }
}

/// x86's `cvttss2si`: `INT_MIN` for a NaN or out-of-range float.
fn cvtt(x: f32) -> i32 {
    if x > -2_147_483_649.0 && x < 2_147_483_648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

/// A control a command names: an index, or a name each synth resolves in its own def (`None` for
/// a name no def has, which is not UTF-8).
#[derive(Clone, Copy)]
pub(crate) enum Control<'a> {
    Index(i32),
    Name(Option<&'a str>),
}

/// What to do to a control: set it, or map it to a control or audio bus (a negative one unmaps).
pub(crate) enum Op {
    Set(f32),
    Map(i32),
    MapAudio(i32),
}

/// Applies `op` to channel `i` of a control.
pub(crate) type Apply<'f, 'a> = dyn FnMut(Control<'a>, i32, Op) -> Result<(), OscError> + 'f;

/// The node `Msg_GetNode` reads (SC_MiscCmds.cpp:39-76): an id, or a path string, which plyphon
/// does not resolve.
pub(crate) fn node(msg: &mut MsgIter<'_>) -> Result<i32, OscError> {
    if msg.next_tag() == b's' {
        return Err(OscError::BadArguments(
            "node path strings are not supported",
        ));
    }
    Ok(msg.geti())
}

/// The control a command names next: a string's name, else an `int` index.
fn control<'a>(msg: &mut MsgIter<'a>) -> Control<'a> {
    if msg.next_tag() == b's' {
        Control::Name(msg.gets().and_then(|name| core::str::from_utf8(name).ok()))
    } else {
        Control::Index(msg.geti())
    }
}

/// The map a `"c<n>"` or `"a<n>"` string names, `sc_atoi` of the rest (SC_Graph.cpp:221-232).
fn string_map(text: &[u8]) -> Option<Op> {
    match text.split_first()? {
        (b'c', rest) => Some(Op::Map(string_bus(rest))),
        (b'a', rest) => Some(Op::MapAudio(string_bus(rest))),
        _ => None,
    }
}

/// `/s_new`'s (`Graph_Ctor`, SC_Graph.cpp:206-273) and `/n_set`'s (SC_MiscCmds.cpp:380-462)
/// controls: a value, a `"c<n>"`/`"a<n>"` map, or a `[...]` array of them on consecutive channels.
/// `/s_new` moves to the next channel after every element, stepping back at `[`; `/n_set` moves
/// after a value or a map. `[` and `]` count up and down a depth the loop runs while nonzero.
pub(crate) fn set<'a>(
    msg: &mut MsgIter<'a>,
    s_new: bool,
    apply: &mut Apply<'_, 'a>,
) -> Result<(), OscError> {
    while msg.remain() >= 8 {
        let control = control(msg);
        let (mut i, mut depth) = (0i32, 0i32);
        loop {
            let at = msg.at();
            let mut next = s_new;
            match msg.next_tag() {
                b'f' | b'i' => {
                    let value = msg.getf();
                    apply(control, i, Op::Set(value))?;
                    next = true;
                }
                // A null string at the message's end is dereferenced in scsynth (undefined
                // behaviour); plyphon ignores it.
                b's' => {
                    if let Some(op) = msg.gets().and_then(string_map) {
                        apply(control, i, op)?;
                        next = true;
                    }
                }
                b']' => {
                    msg.count += 1;
                    depth -= 1;
                }
                b'[' => {
                    msg.count += 1;
                    depth += 1;
                    i -= s_new as i32;
                }
                _ => {}
            }
            i = i.wrapping_add(next as i32);
            if depth == 0 {
                break;
            }
            // Another tag inside an array loops forever without effect in scsynth (undefined
            // behaviour); plyphon ends the message.
            if msg.at() == at {
                msg.stop();
                break;
            }
        }
    }
    Ok(())
}

/// `/n_setn`'s `(control, count, value...)` ranges, each as many values as the message holds
/// (SC_MiscCmds.cpp:519-569).
pub(crate) fn setn<'a>(msg: &mut MsgIter<'a>, apply: &mut Apply<'_, 'a>) -> Result<(), OscError> {
    while msg.remain() > 0 {
        let control = control(msg);
        let n = msg.geti();
        let mut i = 0;
        while msg.remain() > 0 && i < n {
            if msg.next_tag() == b's' {
                if let Some(op) = msg.gets().and_then(string_map) {
                    apply(control, i, op)?;
                }
            } else {
                let value = msg.getf();
                apply(control, i, Op::Set(value))?;
            }
            i += 1;
        }
    }
    Ok(())
}

/// `/n_fill`'s `(control, count, value)` ranges, each followed by a `"c<n>"` that maps the range
/// to consecutive buses, or by a value it fills the range with again (SC_MiscCmds.cpp:571-625).
pub(crate) fn fill<'a>(msg: &mut MsgIter<'a>, apply: &mut Apply<'_, 'a>) -> Result<(), OscError> {
    while msg.remain() >= 12 {
        let control = control(msg);
        let n = msg.geti();
        let value = msg.getf();
        for i in 0..n {
            apply(control, i, Op::Set(value))?;
        }
        if msg.next_tag() == b's' {
            // A null string at the message's end is dereferenced in scsynth (undefined behaviour);
            // plyphon ignores it. `bus + i` past the `int` range is too; plyphon wraps.
            if let Some((b'c', rest)) = msg.gets().and_then(<[u8]>::split_first) {
                let bus = string_bus(rest);
                for i in 0..n {
                    apply(control, i, Op::Map(bus.wrapping_add(i)))?;
                }
            }
        } else {
            let value = msg.getf();
            for i in 0..n {
                apply(control, i, Op::Set(value))?;
            }
        }
    }
    Ok(())
}

/// `/n_map` and `/n_mapa`'s `(control, bus)` pairs, or with `counted` `/n_mapn` and `/n_mapan`'s
/// `(control, bus, count)` triples, mapping channel `i` to `bus + i` unless `bus` is -1
/// (SC_MiscCmds.cpp:286-378). A negative bus unmaps.
pub(crate) fn map<'a>(
    msg: &mut MsgIter<'a>,
    counted: bool,
    audio: bool,
    apply: &mut Apply<'_, 'a>,
) -> Result<(), OscError> {
    while msg.remain() >= if counted { 12 } else { 8 } {
        let control = control(msg);
        let bus = msg.geti();
        let n = if counted { msg.geti() } else { 1 };
        for i in 0..n {
            // `bus + i` past the `int` range is undefined behaviour in scsynth; plyphon wraps.
            let bus = if counted && bus != -1 {
                bus.wrapping_add(i)
            } else {
                bus
            };
            apply(
                control,
                i,
                if audio {
                    Op::MapAudio(bus)
                } else {
                    Op::Map(bus)
                },
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::string::ToString;

    use rosc::OscArray;

    use super::*;

    /// The ops `walk` applies to `args`, printed as harness/msgiter prints scsynth's (ad64eee).
    fn ops(
        args: Vec<OscType>,
        walk: impl for<'a> FnOnce(&mut MsgIter<'a>, &mut Apply<'_, 'a>) -> Result<(), OscError>,
    ) -> Vec<String> {
        let data = data(&args);
        let mut out = Vec::new();
        let mut print = |control, i, op| {
            let control = match control {
                Control::Index(index) => format!("{}", index + i),
                Control::Name(name) => format!("{} {i}", name.unwrap()),
            };
            out.push(match op {
                Op::Set(v) => format!("set {control} {v}"),
                Op::Map(b) => format!("map {control} {b}"),
                Op::MapAudio(b) => format!("mapa {control} {b}"),
            });
            Ok(())
        };
        walk(&mut MsgIter::new(&data), &mut print).unwrap();
        out
    }

    #[test]
    fn walks_controls_as_scsynth() {
        let (s, f, i) = (
            |t: &str| OscType::String(t.to_string()),
            OscType::Float,
            OscType::Int,
        );
        let array = OscType::Array(OscArray {
            content: vec![f(1.0), s("x"), s("c5")],
        });
        let controls = [s("freq"), array, i(2), f(7.5), f(3.7), i(4)];
        let node = |args: &[OscType]| [&[i(1)], args].concat();
        let n_set = ops(node(&controls), |m, a| set(m.tap_node(), false, a));
        assert_eq!(
            n_set,
            ["set freq 0 1", "map freq 1 5", "set 2 7.5", "set 3 4"]
        );
        let s_new = ops(controls.to_vec(), |m, a| set(m, true, a));
        assert_eq!(
            s_new,
            ["set freq 0 1", "map freq 2 5", "set 2 7.5", "set 3 4"]
        );
        let args = [0, 3]
            .map(i)
            .into_iter()
            .chain([f(1.0), s("a2"), s("amp"), f(2.9)]);
        let args: Vec<_> = args.chain([f(0.5), f(0.25), i(7), i(5), f(8.0)]).collect();
        let n_setn = ops(node(&args), |m, a| setn(m.tap_node(), a));
        assert_eq!(
            n_setn,
            ["set 0 1", "mapa 1 2", "mapa 2 0", "set 0 5", "set 1 8"]
        );
        let args = [i(0), i(2), f(0.5), s("c4"), i(5), i(1), f(2.0), f(3.0)];
        let n_fill = ops(node(&args), |m, a| fill(m.tap_node(), a));
        let want = [
            "set 0 0.5",
            "set 1 0.5",
            "map 0 4",
            "map 1 5",
            "set 5 2",
            "set 5 3",
        ];
        assert_eq!(n_fill, want);
        let args = [i(0), i(-3), i(4), s("x"), i(-1), i(2)];
        let n_mapn = ops(node(&args), |m, a| map(m.tap_node(), true, false, a));
        let want = [
            "map 0 -3",
            "map 1 -2",
            "map 2 -1",
            "map 3 0",
            "map x 0 -1",
            "map x 1 -1",
        ];
        assert_eq!(n_mapn, want);
        let n_mapa = ops(node(&[i(0), i(3), i(7)]), |m, a| {
            map(m.tap_node(), false, true, a)
        });
        assert_eq!(n_mapa, ["mapa 0 3"]);
        let past = ops(node(&[i(1), OscType::Double(2.5)]), |m, a| {
            set(m.tap_node(), false, a)
        });
        assert!(past.is_empty());
    }

    impl MsgIter<'_> {
        /// Read past the node, as `Msg_GetNode` does.
        fn tap_node(&mut self) -> &mut Self {
            node(self).unwrap();
            self
        }
    }
}
