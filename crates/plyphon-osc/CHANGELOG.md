# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2](https://github.com/nannou-org/plyphon/compare/plyphon-osc-v0.2.1...plyphon-osc-v0.2.2) - 2026-12-24

### Other

- updated the following local packages: plyphon-dsp, plyphon, plyphon-buffers

## [0.2.1](https://github.com/nannou-org/plyphon/compare/plyphon-osc-v0.2.0...plyphon-osc-v0.2.1) - 2026-12-09

### Other

- Reserve local bus stamps in the synth allocation
- Use SCgf v3 local buffer and bus declarations
- Pin undersized PreparePartConv fills and float bufnums to compiled scsynth
- Port PreparePartConv from scsynth
- Pin odd wavetable fills and x86 OSC casts to compiled scsynth
- Fill odd-length wavetables and cast OSC floats as x86-64 scsynth does
- Run buffer generators against live samples
- Port the b_gen sine and cheby fills exactly from scsynth
- Match scsynth node notifications and tree dumps

## [0.2.0](https://github.com/nannou-org/plyphon/compare/plyphon-osc-v0.1.2...plyphon-osc-v0.2.0) - 2026-09-26

### Fixed

- *(controller)* stop automatic node-id allocation at i32::MAX

## [0.1.2](https://github.com/nannou-org/plyphon/compare/plyphon-osc-v0.1.1...plyphon-osc-v0.1.2) - 2026-07-07

### Other

- updated the following local packages: plyphon, plyphon-buffers

## [0.1.1](https://github.com/nannou-org/plyphon/compare/plyphon-osc-v0.1.0...plyphon-osc-v0.1.1) - 2026-07-02

### Other

- updated the following local packages: plyphon, plyphon-buffers
