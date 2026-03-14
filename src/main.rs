// ═══════════════════════════════════════════════════════════════════════════════
//  convolver v0.2 — High-Resolution FFT Audio Convolver
//
//  Feature 1 — Convoluzione partizionata multi-risoluzione (RealFFT)
//              Stage 0 (partizioni piccole) → Stage 2 (partizioni grandi)
//  Feature 2 — Supporto WAV / FLAC / AIFF / AAC-M4A tramite Symphonia
//  Feature 3 — Pipeline DSP completa: scala IFFT, gain, normalize, trim
//  Feature 4 — Modalità offline (alta qualità) e streaming (RAM stabile)
//  Feature 5 — Architettura ispezionabile: report JSON dettagliato
// ═══════════════════════════════════════════════════════════════════════════════

use hound::{SampleFormat, WavSpec, WavWriter};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use num_complex::Complex;
use realfft::RealFftPlanner;
use rubato::{FftFixedIn, Resampler};
use serde::Serialize;
use std::{collections::HashMap, path::{Path, PathBuf}, time::Instant};

use symphonia::core::{
    audio::SampleBuffer,
    codecs::{DecoderOptions, CODEC_TYPE_NULL},
    errors::Error as SymError,
    formats::FormatOptions,
    io::MediaSourceStream,
    meta::MetadataOptions,
    probe::Hint,
};

// ─── CLI ──────────────────────────────────────────────────────────────────────

struct Args {
    input:              PathBuf,
    ir:                 PathBuf,
    output:             PathBuf,
    mode:               String,    // "offline" | "stream"
    base_partition:     usize,     // 0 = auto
    normalize:          f64,       // target peak (0 = off)
    peak_ceiling:       f64,       // dBFS
    gain_db:            f64,       // manuale
    report:             Option<PathBuf>,
    stream_block:       usize,     // campioni per blocco in streaming
    trim:               bool,
    trim_threshold_db:  f64,
    align:              bool,
}

fn print_usage() {
    println!("Uso: convolver --input <file> --ir <file> --output <file> [opzioni]\n");
    println!("Opzioni:");
    println!("  --mode offline|stream           Modalità di elaborazione (default: offline)");
    println!("  --base-partition <N>            Dimensione base partizioni in campioni (default: auto)");
    println!("  --normalize <0.0-1.0>           Target peak (default: 0.95, 0=off)");
    println!("  --peak-ceiling <dBFS>           True-peak ceiling (default: -0.3)");
    println!("  --gain-db <dB>                  Guadagno manuale aggiuntivo (default: 0.0)");
    println!("  --report <path.json>            Salva report DSP JSON");
    println!("  --stream-block <N>              Dimensione blocco streaming (default: 65536)");
    println!("  --trim                          Taglia pre-delay e coda di silenzio");
    println!("  --trim-threshold <dBFS>         Soglia trim (default: -80)");
    println!("  --no-align                      Disabilita group-delay equalization");
    println!("  --help                          Mostra questo messaggio");
}

fn parse_args() -> Result<Args, Box<dyn std::error::Error>> {
    let raw: Vec<String> = std::env::args().collect();
    if raw.len() < 2 || raw.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        std::process::exit(0);
    }
    let mut map: HashMap<String, String> = HashMap::new();
    let mut flags: Vec<String> = Vec::new();
    let mut i = 1usize;
    while i < raw.len() {
        if raw[i].starts_with("--") {
            if i + 1 < raw.len() && !raw[i + 1].starts_with("--") {
                map.insert(raw[i][2..].to_string(), raw[i + 1].clone());
                i += 2;
            } else {
                flags.push(raw[i][2..].to_string());
                i += 1;
            }
        } else { i += 1; }
    }
    let req = |k: &str| -> Result<String, Box<dyn std::error::Error>> {
        map.get(k).cloned().ok_or_else(|| format!("Argomento obbligatorio mancante: --{k}").into())
    };
    Ok(Args {
        input:             PathBuf::from(req("input")?),
        ir:                PathBuf::from(req("ir")?),
        output:            PathBuf::from(req("output")?),
        mode:              map.get("mode").cloned().unwrap_or_else(|| "offline".into()),
        base_partition:    map.get("base-partition").map(|v| v.parse()).transpose()?.unwrap_or(0),
        normalize:         map.get("normalize").map(|v| v.parse()).transpose()?.unwrap_or(0.95),
        peak_ceiling:      map.get("peak-ceiling").map(|v| v.parse()).transpose()?.unwrap_or(-0.3),
        gain_db:           map.get("gain-db").map(|v| v.parse()).transpose()?.unwrap_or(0.0),
        report:            map.get("report").map(|v| PathBuf::from(v)),
        stream_block:      map.get("stream-block").map(|v| v.parse()).transpose()?.unwrap_or(65536),
        trim:              flags.contains(&"trim".to_string()),
        trim_threshold_db: map.get("trim-threshold").map(|v| v.parse()).transpose()?.unwrap_or(-80.0),
        align:             !flags.contains(&"no-align".to_string()),
    })
}

// ─── AUDIO BUFFER ─────────────────────────────────────────────────────────────

struct AudioBuffer {
    channels:    Vec<Vec<f64>>,
    sample_rate: u32,
}

// ─── FEATURE 2: LETTORE MULTI-FORMATO (SYMPHONIA) ─────────────────────────────

struct AudioStream {
    format:      Box<dyn symphonia::core::formats::FormatReader>,
    decoder:     Box<dyn symphonia::core::codecs::Decoder>,
    track_id:    u32,
    pub sample_rate:  u32,
    pub n_channels:   usize,
    pub n_frames:     Option<u64>,
    buf:         Vec<f64>,   // campioni interleaved in attesa
    eof:         bool,
}

impl AudioStream {
    fn open(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = std::fs::File::open(path)?;
        let mss  = MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        let probed = symphonia::default::get_probe().format(
            &hint, mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )?;
        let mut format = probed.format;
        let track = format.tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
            .ok_or("Nessuna traccia audio trovata")?;
        let track_id   = track.id;
        let sample_rate = track.codec_params.sample_rate.unwrap_or(44100);
        let n_channels  = track.codec_params.channels.map(|c| c.count()).unwrap_or(1);
        let n_frames    = track.codec_params.n_frames;
        let decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &DecoderOptions::default())?;
        Ok(AudioStream { format, decoder, track_id, sample_rate, n_channels, n_frames,
                         buf: Vec::new(), eof: false })
    }

    /// Decodifica e accoda campioni nel buffer interno fino a n_frames frame.
    fn fill(&mut self, need: usize) {
        while !self.eof && self.buf.len() < need * self.n_channels {
            let packet = match self.format.next_packet() {
                Ok(p)  => p,
                Err(_) => { self.eof = true; break; }
            };
            if packet.track_id() != self.track_id { continue; }
            match self.decoder.decode(&packet) {
                Ok(decoded) => {
                    let spec = *decoded.spec();
                    let mut sb = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                    sb.copy_interleaved_ref(decoded);
                    self.buf.extend(sb.samples().iter().map(|&x| x as f64));
                }
                Err(SymError::ResetRequired) => { let _ = self.decoder.reset(); }
                Err(_) => {}
            }
        }
    }

    /// Ritorna al massimo n_frames frame deinterleaved, None se EOF.
    fn read_frames(&mut self, n_frames: usize) -> Option<Vec<Vec<f64>>> {
        self.fill(n_frames);
        if self.buf.is_empty() { return None; }
        let take_fr  = n_frames.min(self.buf.len() / self.n_channels);
        let take_smp = take_fr * self.n_channels;
        let smp: Vec<f64> = self.buf.drain(..take_smp).collect();
        let mut ch: Vec<Vec<f64>> = vec![Vec::with_capacity(take_fr); self.n_channels];
        for (i, &s) in smp.iter().enumerate() { ch[i % self.n_channels].push(s); }
        Some(ch)
    }

    /// Carica l'intero file in memoria.
    fn read_all(mut self) -> AudioBuffer {
        let mut channels: Vec<Vec<f64>> = vec![Vec::new(); self.n_channels];
        while let Some(block) = self.read_frames(65536) {
            for (c, data) in channels.iter_mut().zip(block.iter()) {
                c.extend_from_slice(data);
            }
        }
        AudioBuffer { channels, sample_rate: self.sample_rate }
    }
}

fn read_audio(path: &Path) -> Result<AudioBuffer, Box<dyn std::error::Error>> {
    Ok(AudioStream::open(path)?.read_all())
}

// ─── WRITER WAV 32-bit float ──────────────────────────────────────────────────

fn create_writer(path: &Path, n_ch: u16, sr: u32)
    -> Result<WavWriter<std::io::BufWriter<std::fs::File>>, Box<dyn std::error::Error>>
{
    Ok(WavWriter::create(path, WavSpec {
        channels: n_ch, sample_rate: sr,
        bits_per_sample: 32, sample_format: SampleFormat::Float,
    })?)
}


// ─── RESAMPLING AUTOMATICO (rubato FftFixedIn) ────────────────────────────────
//
//  Porta l'IR al sample rate dell'input prima della convoluzione.
//  FftFixedIn: resampler FFT a fase lineare, qualità professionale.
//  Elabora a blocchi di 1024 campioni, gestisce canali multipli in parallelo.

fn resample_audio(
    buf:       &AudioBuffer,
    target_sr: u32,
) -> Result<AudioBuffer, Box<dyn std::error::Error>> {
    if buf.sample_rate == target_sr {
        return Ok(AudioBuffer {
            channels:    buf.channels.clone(),
            sample_rate: target_sr,
        });
    }

    let ratio    = target_sr as f64 / buf.sample_rate as f64;
    let n_ch     = buf.channels.len();
    let chunk_in = 1024usize;

    let mut resampler = FftFixedIn::<f64>::new(
        buf.sample_rate as usize,
        target_sr as usize,
        chunk_in,
        2,     // sub_chunks: bilancia qualità/latenza
        n_ch,
    )?;

    let total_in  = buf.channels[0].len();
    let total_out = (total_in as f64 * ratio).ceil() as usize + chunk_in;
    let mut out_ch: Vec<Vec<f64>> = vec![Vec::with_capacity(total_out); n_ch];
    let mut pos   = 0usize;

    loop {
        let end = (pos + chunk_in).min(total_in);
        let frame: Vec<Vec<f64>> = (0..n_ch).map(|c| {
            let mut v = buf.channels[c][pos..end].to_vec();
            v.resize(chunk_in, 0.0);  // zero-pad ultimo blocco
            v
        }).collect();

        let resampled = resampler.process(&frame, None)?;
        for (c, block) in resampled.iter().enumerate() {
            out_ch[c].extend_from_slice(block);
        }

        if end >= total_in { break; }
        pos = end;
    }

    // Tronca alla lunghezza teorica esatta
    let expected = (total_in as f64 * ratio).round() as usize;
    for ch in out_ch.iter_mut() { ch.truncate(expected); }

    Ok(AudioBuffer { channels: out_ch, sample_rate: target_sr })
}

// ─── FEATURE 1: PARTITIONED MULTI-RESOLUTION CONVOLUTION ─────────────────────
//
//  L'IR viene diviso in 3 stage con partition_size crescente:
//    Stage 0: P = base_p       → primissimi campioni dell'IR (risposta transiente)
//    Stage 1: P = base_p * 4   → porzione intermedia
//    Stage 2: P = base_p * 16  → coda lunga (elaborata con FFT grandi ed efficienti)
//
//  Ogni stage usa Overlap-Add:
//    fft_size = 2 * partition_size
//    Per ogni blocco input × ogni partizione IR:
//      FFT(input_block) × FFT(ir_chunk) → IFFT → accumulato in output
//
//  Usando RealFFT (campioni reali) si dimezza la memoria rispetto alla FFT complessa.

struct StageInfo {
    partition_size: usize,
    fft_size:       usize,
    ir_start:       usize,
    ir_end:         usize,
    n_partitions:   usize,
}

struct PartitionedIR {
    stages:        Vec<(StageInfo, Vec<Vec<Complex<f32>>>)>,
    total_ir_len:  usize,
    max_partition: usize,
}

fn choose_base_partition(ir_len: usize, forced: usize) -> usize {
    if forced > 0 { return forced.next_power_of_two(); }
    // Euristicamente: ~0.1s di latenza minima, minimo 256, massimo 4096
    let ms10 = 441usize; // ~10ms @ 44100
    ms10.next_power_of_two().clamp(256, 4096)
}

fn build_partitioned_ir(ir: &[f64], base_p: usize) -> PartitionedIR {
    let ir_len = ir.len();
    // Stage boundaries: 8×P0 campioni, poi 8×P1, poi tutto il resto
    let p0 = base_p;
    let p1 = base_p * 4;
    let p2 = base_p * 16;
    let bound0 = (8 * p0).min(ir_len);
    let bound1 = (bound0 + 8 * p1).min(ir_len);

    let stage_defs: &[(usize, usize, usize)] = &[
        (p0, 0,      bound0),
        (p1, bound0, bound1),
        (p2, bound1, ir_len),
    ];

    let mut planner = RealFftPlanner::<f32>::new();
    let mut stages  = Vec::new();
    let mut max_p   = 0usize;

    for &(p, ir_start, ir_end) in stage_defs {
        if ir_start >= ir_end { continue; }
        let fft_size   = p * 2;
        let stage_len  = ir_end - ir_start;
        let n_parts    = (stage_len + p - 1) / p;
        let r2c        = planner.plan_fft_forward(fft_size);
        let mut spectra: Vec<Vec<Complex<f32>>> = Vec::with_capacity(n_parts);

        for k in 0..n_parts {
            let s = ir_start + k * p;
            let e = (s + p).min(ir_end);
            let mut buf = vec![0.0f32; fft_size];
            for (i, &v) in ir[s..e].iter().enumerate() { buf[i] = v as f32; }
            let mut spec = r2c.make_output_vec();
            r2c.process(&mut buf, &mut spec).unwrap();
            spectra.push(spec);
        }

        max_p = max_p.max(p);
        stages.push((StageInfo { partition_size: p, fft_size, ir_start, ir_end, n_partitions: n_parts }, spectra));
    }

    PartitionedIR { stages, total_ir_len: ir_len, max_partition: max_p }
}

/// Convolve un canale con il PartitionedIR usando overlap-add.
/// Utilizzata sia offline (intero input) sia per ogni blocco in streaming.
fn convolve_channel(
    input: &[f64],
    pir:   &PartitionedIR,
    pb:    Option<&ProgressBar>,
) -> Vec<f64> {
    // output_len con margine per sicurezza boundary
    let output_len = input.len() + pir.total_ir_len + pir.max_partition;
    let mut output = vec![0.0f64; output_len];

    // Conta lavoro totale per progress bar
    if let Some(pb) = pb {
        let total: u64 = pir.stages.iter().map(|(info, _)| {
            let ni = (input.len() + info.partition_size - 1) / info.partition_size;
            (ni * info.n_partitions) as u64
        }).sum();
        pb.set_length(total);
    }

    let mut planner = RealFftPlanner::<f32>::new();

    for (info, ir_spectra) in &pir.stages {
        let p        = info.partition_size;
        let fft_sz   = info.fft_size;
        let scale    = 1.0f64 / fft_sz as f64;
        let r2c      = planner.plan_fft_forward(fft_sz);
        let c2r      = planner.plan_fft_inverse(fft_sz);
        let n_in_blk = (input.len() + p - 1) / p;

        for in_i in 0..n_in_blk {
            let in_start = in_i * p;
            let in_end   = (in_start + p).min(input.len());

            let mut in_buf = vec![0.0f32; fft_sz];
            for (j, &v) in input[in_start..in_end].iter().enumerate() {
                in_buf[j] = v as f32;
            }
            let mut in_spec = r2c.make_output_vec();
            r2c.process(&mut in_buf, &mut in_spec).unwrap();

            for (ir_i, ir_spec) in ir_spectra.iter().enumerate() {
                // Prodotto in frequenza
                let mut conv_spec: Vec<Complex<f32>> = in_spec.iter()
                    .zip(ir_spec.iter())
                    .map(|(a, b)| a * b)
                    .collect();

                // IFFT
                let mut out_buf = c2r.make_output_vec();
                c2r.process(&mut conv_spec, &mut out_buf).unwrap();

                // Accumulazione overlap-add
                let offset = in_start + info.ir_start + ir_i * p;
                for (j, &v) in out_buf.iter().enumerate() {
                    let oi = offset + j;
                    if oi < output.len() {
                        output[oi] += v as f64 * scale;
                    }
                }
                if let Some(pb) = pb { pb.inc(1); }
            }
        }
    }

    // Tronca al risultato corretto
    output.truncate(input.len() + pir.total_ir_len - 1);
    output
}

// ─── FEATURE 4 (offline): STIMA RITARDO GROUP DELAY + ALLINEAMENTO ────────────

fn estimate_delay(reference: &[f64], target: &[f64]) -> isize {
    let n   = (reference.len() + target.len()).next_power_of_two();
    let mut planner: RealFftPlanner<f64> = RealFftPlanner::new();
    let r2c = planner.plan_fft_forward(n);
    let c2r = planner.plan_fft_inverse(n);

    let pad = |sig: &[f64]| -> Vec<f64> {
        let mut v = sig.to_vec();
        v.resize(n, 0.0);
        v
    };
    let mut ra = pad(reference); let mut sa = r2c.make_output_vec();
    let mut rb = pad(target);    let mut sb = r2c.make_output_vec();
    r2c.process(&mut ra, &mut sa).unwrap();
    r2c.process(&mut rb, &mut sb).unwrap();

    let mut xc_spec: Vec<Complex<f64>> = sa.iter().zip(sb.iter())
        .map(|(a, b)| Complex::new(a.re * b.re + a.im * b.im,
                                    a.im * b.re - a.re * b.im))
        .collect();
    let mut xc = c2r.make_output_vec();
    c2r.process(&mut xc_spec, &mut xc).unwrap();

    let sc = 1.0 / n as f64;
    let pi = xc.iter().enumerate()
        .max_by(|(_, a), (_, b)| (*a * sc).abs().partial_cmp(&(*b * sc).abs()).unwrap())
        .map(|(i, _)| i).unwrap_or(0);

    if pi <= n / 2 { pi as isize } else { pi as isize - n as isize }
}

fn apply_delay(ch: &[f64], delay: isize) -> Vec<f64> {
    let n = ch.len();
    let mut out = vec![0.0f64; n];
    if delay >= 0 {
        let d = delay as usize;
        if d < n { out[d..].copy_from_slice(&ch[..n - d]); }
    } else {
        let d = (-delay) as usize;
        if d < n { out[..n - d].copy_from_slice(&ch[d..]); }
    }
    out
}

// ─── FEATURE 3: PIPELINE DSP ──────────────────────────────────────────────────

fn peak_linear(channels: &[Vec<f64>]) -> f64 {
    channels.iter().flat_map(|c| c.iter()).map(|s| s.abs()).fold(0.0f64, f64::max)
}

fn rms_db(ch: &[f64]) -> f64 {
    let r = (ch.iter().map(|s| s * s).sum::<f64>() / ch.len() as f64).sqrt();
    if r > 1e-12 { 20.0 * r.log10() } else { -120.0 }
}

fn apply_gain(channels: &mut Vec<Vec<f64>>, gain_lin: f64) {
    for ch in channels.iter_mut() {
        for s in ch.iter_mut() { *s *= gain_lin; }
    }
}

fn normalize_peak(channels: &mut Vec<Vec<f64>>, target: f64, ceiling_db: f64) -> f64 {
    let peak = peak_linear(channels);
    if peak < 1e-10 { return 0.0; }
    let ceil_lin = 10.0f64.powf(ceiling_db / 20.0);
    let gain = (target / peak).min(ceil_lin / peak);
    apply_gain(channels, gain);
    20.0 * gain.log10()
}

fn true_peak_limit(channels: &mut Vec<Vec<f64>>, ceiling_db: f64) {
    let ceiling = 10.0f64.powf(ceiling_db / 20.0);
    for ch in channels.iter_mut() {
        let n = ch.len();
        let mut i = 0;
        while i < n {
            if ch[i].abs() > ceiling {
                let g = ceiling / ch[i].abs();
                let lo = i.saturating_sub(2);
                let hi = (i + 3).min(n);
                for j in lo..hi { ch[j] *= g; }
            }
            i += 1;
        }
    }
}

/// Trim pre-delay e coda silenziosa. Ritorna (trimmed, pre_samples, tail_samples).
fn trim_silence(ch: &[f64], threshold_db: f64) -> (Vec<f64>, usize, usize) {
    let threshold = 10.0f64.powf(threshold_db / 20.0);
    let first = ch.iter().position(|s| s.abs() > threshold).unwrap_or(0);
    let last  = ch.iter().rposition(|s| s.abs() > threshold).unwrap_or(ch.len() - 1);
    if first > last { return (vec![0.0f64; 1], 0, 0); }
    (ch[first..=last].to_vec(), first, ch.len() - 1 - last)
}

// ─── ANALISI SPETTRALE (per report) ──────────────────────────────────────────

fn octave_peaks(ch: &[f64], sr: u32) -> Vec<(String, f64)> {
    let n = ch.len().next_power_of_two().min(1 << 20);
    let mut planner: RealFftPlanner<f64> = RealFftPlanner::new();
    let r2c = planner.plan_fft_forward(n);
    let mut buf = vec![0.0f64; n];
    let len = ch.len().min(n);
    buf[..len].copy_from_slice(&ch[..len]);
    let mut spec = r2c.make_output_vec();
    r2c.process(&mut buf, &mut spec).unwrap();

    let bin = sr as f64 / n as f64;
    [
        (31.25f64, 62.5,   "31Hz"),  (62.5,  125.0,  "63Hz"),
        (125.0, 250.0, "125Hz"),     (250.0, 500.0,  "250Hz"),
        (500.0, 1000.0, "500Hz"),    (1000.0,2000.0,  "1kHz"),
        (2000.0,4000.0, "2kHz"),     (4000.0,8000.0,  "4kHz"),
        (8000.0,16000.0,"8kHz"),
    ].iter().map(|(lo, hi, name)| {
        let lo_b = (*lo / bin) as usize;
        let hi_b = ((*hi / bin) as usize).min(spec.len() - 1);
        let pk   = spec[lo_b..=hi_b].iter()
            .map(|c| c.norm() / n as f64).fold(0.0f64, f64::max);
        (name.to_string(), if pk > 1e-12 { 20.0 * pk.log10() } else { -120.0 })
    }).collect()
}

// ─── FEATURE 4 (streaming): ELABORAZIONE BLOCK-BASED ─────────────────────────
//
//  L'input viene decodificato in blocchi di `block_size` campioni.
//  Ogni blocco viene convoluto con l'IR completo (via PartitionedIR)
//  e scritto subito in output tramite overlap-add, mantenendo in RAM
//  solo il buffer di overlap (ir_len-1 campioni per canale).

struct StreamStats {
    frames_written: usize,
    peak_db:        f64,
    rms_db:         Vec<f64>,
}

fn process_stream(
    input_path:  &Path,
    ir_channels: &[Vec<f64>],
    pir_list:    &[PartitionedIR],
    output_path: &Path,
    args:        &Args,
    pb:          &ProgressBar,
) -> Result<StreamStats, Box<dyn std::error::Error>> {

    let mut stream   = AudioStream::open(input_path)?;
    let n_ch         = stream.n_channels;
    let sr           = stream.sample_rate;
    let ir_len       = pir_list[0].total_ir_len;
    let total_frames = stream.n_frames;
    let block_size   = args.stream_block;
    let gain_lin     = 10.0f64.powf(args.gain_db / 20.0);
    let ceiling      = 10.0f64.powf(args.peak_ceiling / 20.0);

    if let Some(tf) = total_frames { pb.set_length(tf); }

    let mut writer = create_writer(output_path, n_ch as u16, sr)?;
    let mut overlap: Vec<Vec<f64>> = vec![vec![0.0f64; ir_len]; n_ch];
    let mut frames_written = 0usize;
    let mut global_peak    = 0.0f64;
    let mut rms_acc:  Vec<f64> = vec![0.0f64; n_ch];
    let mut rms_cnt:  usize   = 0;

    while let Some(block) = stream.read_frames(block_size) {
        let n_fr  = block[0].len();
        let mut out_interleaved = vec![0.0f64; n_fr * n_ch];

        for ch_idx in 0..n_ch {
            let pir    = &pir_list[ch_idx.min(pir_list.len() - 1)];
            let conv   = convolve_channel(&block[ch_idx], pir, None);
            // conv ha lunghezza n_fr + ir_len - 1

            // Overlap-add: somma il residuo del blocco precedente
            let mut full = conv;
            for i in 0..overlap[ch_idx].len() {
                if i < full.len() { full[i] += overlap[ch_idx][i]; }
            }

            // Applica guadagno + true-peak limiting per campione
            for s in full.iter_mut() { *s *= gain_lin; }
            let clamp_val = ceiling;
            for s in full.iter_mut() {
                if s.abs() > clamp_val { *s = clamp_val * s.signum(); }
            }

            // Statistiche
            for &s in &full[..n_fr] {
                global_peak = global_peak.max(s.abs());
            }
            rms_acc[ch_idx] += full[..n_fr].iter().map(|s| s * s).sum::<f64>();

            // Scrivi first n_fr campioni
            for i in 0..n_fr {
                out_interleaved[i * n_ch + ch_idx] = full[i].clamp(-1.0, 1.0);
            }

            // Salva tail come nuovo overlap
            let tail_start = n_fr;
            let tail_len   = ir_len.saturating_sub(1).min(full.len().saturating_sub(tail_start));
            overlap[ch_idx] = vec![0.0f64; ir_len.saturating_sub(1)];
            if tail_len > 0 {
                overlap[ch_idx][..tail_len]
                    .copy_from_slice(&full[tail_start..tail_start + tail_len]);
            }
        }

        // Scrivi output interleaved
        for i in 0..n_fr {
            for ch in 0..n_ch {
                writer.write_sample(out_interleaved[i * n_ch + ch] as f32)?;
            }
        }

        rms_cnt += n_fr;
        frames_written += n_fr;
        pb.inc(n_fr as u64);
    }

    // Flush overlap residuo
    let tail_len = ir_len.saturating_sub(1);
    for i in 0..tail_len {
        for ch in 0..n_ch {
            let s = if i < overlap[ch].len() { overlap[ch][i] } else { 0.0 };
            writer.write_sample(s.clamp(-1.0, 1.0) as f32)?;
        }
    }
    frames_written += tail_len;

    writer.finalize()?;
    pb.finish();

    let peak_db = if global_peak > 1e-12 { 20.0 * global_peak.log10() } else { -120.0 };
    let rms: Vec<f64> = rms_acc.iter().map(|&acc| {
        let r = (acc / rms_cnt.max(1) as f64).sqrt();
        if r > 1e-12 { 20.0 * r.log10() } else { -120.0 }
    }).collect();

    Ok(StreamStats { frames_written, peak_db, rms_db: rms })
}

// ─── FEATURE 5: REPORT JSON ───────────────────────────────────────────────────

#[derive(Serialize)]
struct StageReport {
    stage:          usize,
    partition_size: usize,
    fft_size:       usize,
    ir_start:       usize,
    ir_end:         usize,
    n_partitions:   usize,
    ir_coverage_ms: f64,
}

#[derive(Serialize)]
struct SpectralBand { band: String, peak_db: f64 }

#[derive(Serialize)]
struct Report {
    version:                    &'static str,
    mode:                       String,
    input_file:                 String,
    ir_file:                    String,
    output_file:                String,
    sample_rate_hz:             u32,
    channels:                   usize,
    input_duration_sec:         f64,
    ir_duration_sec:            f64,
    output_duration_sec:        f64,
    ir_original_sr:             u32,
    ir_resampled:               bool,
    ir_resampled_from_hz:       Option<u32>,
    ir_len_after_resample:      usize,
    // Feature 1: architettura partizionata
    base_partition_size:        usize,
    stages:                     Vec<StageReport>,
    total_ir_partitions:        usize,
    estimated_fft_ops:          u64,
    // Feature 3: pipeline DSP
    gain_db_applied:            f64,
    normalize_gain_db:          Option<f64>,
    peak_ceiling_dbfs:          f64,
    trim_pre_samples:           Option<usize>,
    trim_tail_samples:          Option<usize>,
    group_delays_samples:       Vec<isize>,
    // Output stats
    output_peak_dbfs:           f64,
    output_rms_dbfs:            Vec<f64>,
    output_latency_samples:     usize,
    octave_bands_ch0:           Vec<SpectralBand>,
    // Performance
    processing_time_ms:         u64,
}

fn build_stage_reports(pir: &PartitionedIR, sr: u32) -> Vec<StageReport> {
    pir.stages.iter().enumerate().map(|(i, (info, _))| StageReport {
        stage:          i,
        partition_size: info.partition_size,
        fft_size:       info.fft_size,
        ir_start:       info.ir_start,
        ir_end:         info.ir_end,
        n_partitions:   info.n_partitions,
        ir_coverage_ms: (info.ir_end - info.ir_start) as f64 * 1000.0 / sr as f64,
    }).collect()
}

fn estimate_fft_ops(pir: &PartitionedIR, input_len: usize) -> u64 {
    pir.stages.iter().map(|(info, _)| {
        let n_in = (input_len + info.partition_size - 1) / info.partition_size;
        let fft_ops_each = (info.fft_size as f64 * (info.fft_size as f64).log2()) as u64;
        // n_in forward FFT + n_in × n_ir_parts inverse FFT
        ((n_in as u64) + (n_in * info.n_partitions) as u64) * fft_ops_each
    }).sum()
}

// ─── MAIN ─────────────────────────────────────────────────────────────────────

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    let t0   = Instant::now();

    println!("\n╔══════════════════════════════════════════════════════════════╗");
    println!(  "║   🎛️   Audio FFT Convolver  v0.2 — Multi-Res Partitioned   ║");
    println!(  "╚══════════════════════════════════════════════════════════════╝\n");

    // ── Informazioni input (peek senza caricare) ─────────────────────────────
    let input_stream_info = AudioStream::open(&args.input)?;
    let n_ch_in = input_stream_info.n_channels;
    let sr_in   = input_stream_info.sample_rate;
    let n_fr_in = input_stream_info.n_frames;
    drop(input_stream_info);

    let dur_in_str = n_fr_in.map(|f| format!("{:.2}s", f as f64 / sr_in as f64))
        .unwrap_or_else(|| "?s".into());
    println!("📂 Input  : {}  {}ch  {}Hz  {}", args.input.display(), n_ch_in, sr_in, dur_in_str);

    // ── Carica IR ────────────────────────────────────────────────────────────
    print!("📂 IR     : {} … ", args.ir.display());
    let ir_raw = read_audio(&args.ir)?;
    let ir_original_sr = ir_raw.sample_rate;
    println!("{:.3}s  {}ch  {}Hz",
        ir_raw.channels[0].len() as f64 / ir_raw.sample_rate as f64,
        ir_raw.channels.len(), ir_raw.sample_rate);

    // ── Resampling automatico IR → sr input ──────────────────────────────────
    let ir_buf = if ir_raw.sample_rate != sr_in {
        println!("🔄 Resampling IR: {}Hz → {}Hz (rubato FftFixedIn) …",
            ir_raw.sample_rate, sr_in);
        let resampled = resample_audio(&ir_raw, sr_in)?;
        println!("   {} campioni → {} campioni  ({:.3}s)",
            ir_raw.channels[0].len(),
            resampled.channels[0].len(),
            resampled.channels[0].len() as f64 / sr_in as f64);
        resampled
    } else {
        ir_raw
    };
    let ir_resampled      = ir_buf.sample_rate == sr_in && ir_original_sr != sr_in;
    let ir_resampled_from = if ir_resampled { Some(ir_original_sr) } else { None };

    let ir_len = ir_buf.channels[0].len();
    let base_p = choose_base_partition(ir_len, args.base_partition);

    // Costruisci PartitionedIR per ogni canale dell'IR
    print!("🔬 Costruzione PartitionedIR (base={base_p})… ");
    let pir_list: Vec<PartitionedIR> = ir_buf.channels.iter()
        .map(|ch| build_partitioned_ir(ch, base_p))
        .collect();
    let pir0 = &pir_list[0];
    let total_parts: usize = pir0.stages.iter().map(|(info, _)| info.n_partitions).sum();
    println!("OK  ({} stage, {} partizioni totali)", pir0.stages.len(), total_parts);

    // Report stage
    for (i, (info, _)) in pir0.stages.iter().enumerate() {
        println!("   Stage {:1}  P={:6}  FFT={:6}  IR[{:6}..{:6}]  {} partizioni",
            i, info.partition_size, info.fft_size, info.ir_start, info.ir_end, info.n_partitions);
    }
    println!("🎚️  Modalità: {}  |  Guadagno: {:+.1}dB  |  Normalize: {}  |  Trim: {}",
        args.mode.to_uppercase(), args.gain_db,
        if args.normalize > 0.0 { format!("peak {:.2}", args.normalize) } else { "off".into() },
        if args.trim { "sì" } else { "no" });

    let mp  = MultiProgress::new();
    let sty = ProgressStyle::with_template(
        "  {msg:30} [{bar:34.cyan/blue}] {pos}/{len}  {elapsed_precise}"
    ).unwrap().progress_chars("█▓▒░");

    // ─────────────────────────────────────────────────────────────────────────
    //  BRANCH A: STREAMING (RAM stabile, scrittura incrementale)
    // ─────────────────────────────────────────────────────────────────────────
    if args.mode == "stream" {
        println!("\n🌊 Modalità STREAMING  (block={} campioni)", args.stream_block);
        let pb = mp.add(ProgressBar::new(0));
        pb.set_style(sty.clone());
        pb.set_message("Streaming…");

        let stats = process_stream(
            &args.input, &ir_buf.channels, &pir_list, &args.output, &args, &pb)?;

        let elapsed = t0.elapsed();
        println!("\n┌─────────────────────────────────────────────────────┐");
        println!(  "│  ✅ Streaming completato in {:.2}s               │", elapsed.as_secs_f64());
        println!(  "│  🔊 Peak output : {:.2} dBFS                    │", stats.peak_db);
        for (i, r) in stats.rms_db.iter().enumerate() {
            println!("│  📈 RMS ch{}     : {:.2} dBFS                    │", i+1, r);
        }
        println!(  "└─────────────────────────────────────────────────────┘\n");

        if let Some(rp) = &args.report {
            let sr = sr_in;
            let report = Report {
                version:                 "0.2",
                mode:                    "stream".into(),
                input_file:              args.input.display().to_string(),
                ir_file:                 args.ir.display().to_string(),
                output_file:             args.output.display().to_string(),
                sample_rate_hz:          sr,
                channels:                n_ch_in,
                input_duration_sec:      n_fr_in.unwrap_or(0) as f64 / sr as f64,
                ir_duration_sec:         ir_len as f64 / sr_in as f64,
                output_duration_sec:     stats.frames_written as f64 / sr as f64,
                ir_original_sr:          ir_original_sr,
                ir_resampled:            ir_resampled,
                ir_resampled_from_hz:    ir_resampled_from,
                ir_len_after_resample:   ir_len,
                base_partition_size:     base_p,
                stages:                  build_stage_reports(pir0, sr),
                total_ir_partitions:     total_parts,
                estimated_fft_ops:       0,
                gain_db_applied:         args.gain_db,
                normalize_gain_db:       None,
                peak_ceiling_dbfs:       args.peak_ceiling,
                trim_pre_samples:        None,
                trim_tail_samples:       None,
                group_delays_samples:    vec![0; n_ch_in],
                output_peak_dbfs:        stats.peak_db,
                output_rms_dbfs:         stats.rms_db,
                output_latency_samples:  ir_len - 1,
                octave_bands_ch0:        vec![],
                processing_time_ms:      elapsed.as_millis() as u64,
            };
            std::fs::write(rp, serde_json::to_string_pretty(&report)?)?;
            println!("📋 Report JSON: {}", rp.display());
        }
        return Ok(());
    }

    // ─────────────────────────────────────────────────────────────────────────
    //  BRANCH B: OFFLINE (alta qualità, elaborazione completa in RAM)
    // ─────────────────────────────────────────────────────────────────────────
    println!("\n🏁 Modalità OFFLINE  (alta qualità)");
    print!("📥 Caricamento input… ");
    let input_buf = read_audio(&args.input)?;
    println!("{:.3}s", input_buf.channels[0].len() as f64 / sr_in as f64);

    let n_ch = input_buf.channels.len();
    let fft_ops = estimate_fft_ops(pir0, input_buf.channels[0].len());
    println!("📐 FFT ops stimate: {:.2}M\n", fft_ops as f64 / 1e6);

    // Convoluzione per canale
    let mut out_ch: Vec<Vec<f64>> = Vec::with_capacity(n_ch);
    for ch_idx in 0..n_ch {
        let pb = mp.add(ProgressBar::new(0));
        pb.set_style(sty.clone());
        pb.set_message(format!("Canale {}/{}", ch_idx+1, n_ch));
        let pir = &pir_list[ch_idx.min(pir_list.len() - 1)];
        let res = convolve_channel(&input_buf.channels[ch_idx], pir, Some(&pb));
        pb.finish_with_message(format!("Canale {}/{} ✓", ch_idx+1, n_ch));
        out_ch.push(res);
    }

    // Group-delay equalization
    let mut delays: Vec<isize> = vec![0isize; n_ch];
    if args.align && n_ch > 1 {
        println!("\n🔧 Group-Delay Equalization…");
        let ref_ch = out_ch[0].clone();
        for ch in 1..n_ch {
            let d = estimate_delay(&ref_ch, &out_ch[ch]);
            delays[ch] = d;
            if d != 0 {
                println!("   ch{} → {:+} campioni ({:+.2}ms)", ch+1, d,
                    d as f64 * 1000.0 / sr_in as f64);
                out_ch[ch] = apply_delay(&out_ch[ch], -d);
            } else {
                println!("   ch{} → allineato", ch+1);
            }
        }
    }

    // Pipeline DSP: guadagno manuale
    let gain_lin = 10.0f64.powf(args.gain_db / 20.0);
    if args.gain_db.abs() > 0.01 {
        println!("\n🎚️  Gain manuale: {:+.1}dB", args.gain_db);
        apply_gain(&mut out_ch, gain_lin);
    }

    // Trim pre-delay e coda
    let mut trim_pre  = 0usize;
    let mut trim_tail = 0usize;
    if args.trim {
        println!("✂️  Trim silenzio (soglia {}dBFS)…", args.trim_threshold_db);
        let (trimmed, pre, tail) = trim_silence(&out_ch[0], args.trim_threshold_db);
        trim_pre  = pre;
        trim_tail = tail;
        for ch in out_ch.iter_mut() {
            let end = ch.len().saturating_sub(trim_tail);
            let start = trim_pre.min(end);
            *ch = ch[start..end].to_vec();
        }
        println!("   Pre rimosso: {} camp  Coda rimossa: {} camp", trim_pre, trim_tail);
    }

    // Normalizzazione peak
    let mut norm_gain_db: Option<f64> = None;
    if args.normalize > 0.0 {
        println!("📊 Normalizzazione peak → {:.2} (ceiling {:.1}dBFS)…",
            args.normalize, args.peak_ceiling);
        let g = normalize_peak(&mut out_ch, args.normalize, args.peak_ceiling);
        norm_gain_db = Some(g);
        println!("   Gain applicato: {:+.2}dB", g);
    }

    // True-peak limiter
    println!("🔒 True-Peak Limiter (ceiling {:.1}dBFS)…", args.peak_ceiling);
    true_peak_limit(&mut out_ch, args.peak_ceiling);

    // Statistiche
    let pk_lin  = peak_linear(&out_ch);
    let pk_db   = if pk_lin > 1e-12 { 20.0 * pk_lin.log10() } else { -120.0 };
    let rms_v:  Vec<f64> = out_ch.iter().map(|c| rms_db(c)).collect();
    let bands   = octave_peaks(&out_ch[0], sr_in);
    let out_dur = out_ch[0].len() as f64 / sr_in as f64;

    // Scrittura output
    println!("\n💾 Scrittura: {}", args.output.display());
    let mut writer = create_writer(&args.output, n_ch as u16, sr_in)?;
    let n_frames   = out_ch[0].len();
    for i in 0..n_frames {
        for ch in &out_ch {
            writer.write_sample(ch[i].clamp(-1.0, 1.0) as f32)?;
        }
    }
    writer.finalize()?;

    let elapsed = t0.elapsed();

    println!("\n┌───────────────────────────────────────────────────────────┐");
    println!(  "│  ✅ Completato in {:.2}s                               │", elapsed.as_secs_f64());
    println!(  "│  🔊 Peak output : {:.2} dBFS                          │", pk_db);
    for (i, r) in rms_v.iter().enumerate() {
        println!("│  📈 RMS ch{}     : {:.2} dBFS                          │", i+1, r);
    }
    println!(  "│  ⏳ Latenza IR  : {} campioni ({:.2}ms)               │",
        ir_len - 1, (ir_len - 1) as f64 * 1000.0 / sr_in as f64);
    println!(  "│  🎵 Durata out  : {:.3}s                               │", out_dur);
    println!(  "│  🔬 Spettro ch1 :                                      │");
    for (band, db) in &bands {
        println!("│     {:8} → {:7.1} dBFS                           │", band, db);
    }
    println!(  "└───────────────────────────────────────────────────────────┘");

    // Report JSON
    if let Some(rp) = &args.report {
        let in_dur = input_buf.channels[0].len() as f64 / sr_in as f64;
        let report = Report {
            version:                 "0.2",
            mode:                    "offline".into(),
            input_file:              args.input.display().to_string(),
            ir_file:                 args.ir.display().to_string(),
            output_file:             args.output.display().to_string(),
            sample_rate_hz:          sr_in,
            channels:                n_ch,
            input_duration_sec:      in_dur,
            ir_duration_sec:         ir_len as f64 / sr_in as f64,
            output_duration_sec:     out_dur,
            ir_original_sr:          ir_original_sr,
            ir_resampled:            ir_resampled,
            ir_resampled_from_hz:    ir_resampled_from,
            ir_len_after_resample:   ir_len,
            base_partition_size:     base_p,
            stages:                  build_stage_reports(pir0, sr_in),
            total_ir_partitions:     total_parts,
            estimated_fft_ops:       fft_ops,
            gain_db_applied:         args.gain_db,
            normalize_gain_db:       norm_gain_db,
            peak_ceiling_dbfs:       args.peak_ceiling,
            trim_pre_samples:        if args.trim { Some(trim_pre) } else { None },
            trim_tail_samples:       if args.trim { Some(trim_tail) } else { None },
            group_delays_samples:    delays,
            output_peak_dbfs:        pk_db,
            output_rms_dbfs:         rms_v,
            output_latency_samples:  ir_len - 1,
            octave_bands_ch0:        bands.into_iter()
                .map(|(b, db)| SpectralBand { band: b, peak_db: db }).collect(),
            processing_time_ms:      elapsed.as_millis() as u64,
        };
        std::fs::write(rp, serde_json::to_string_pretty(&report)?)?;
        println!("\n📋 Report JSON: {}", rp.display());
    }

    println!();
    Ok(())
}
