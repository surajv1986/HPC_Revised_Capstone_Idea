// Builds docs/Final_Project_Report.docx. Usage: node build_report.js <figures-dir> <output.docx>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, Footer, PageNumber,
  AlignmentType, HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat,
} = require("docx");

const FIG = process.argv[2];
const OUT = process.argv[3];
const FONT = "Calibri";
const W = 9026; // A4 with 1 inch margins, DXA

function runs(text, base = {}) {
  // **bold**, _italic_ and [[placeholder]] inline markup
  const out = [];
  const re = /(\*\*[^*]+\*\*|\[\[[^\]]+\]\])/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("[[")) out.push(new TextRun({ text: "[" + t.slice(2, -2) + "]", highlight: "yellow", ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (t, o = {}) => new Paragraph({ children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 276 }, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const B = (t) => new Paragraph({ children: runs(t), numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 276 } });
const CODE = (t) => new Paragraph({ children: [new TextRun({ text: t, font: "Consolas", size: 16 })], spacing: { after: 0 }, shading: { type: ShadingType.CLEAR, fill: "F3F3F3" } });
const CAP = (t) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, children: runs(t, { size: 19, color: "444444" }), spacing: { before: 60, after: 200 }, keepLines: true });

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function FIGURE(name, caption, widthIn = 6.27) {
  const file = path.join(FIG, name);
  const { w, h } = pngSize(file);
  const px = Math.round(widthIn * 96);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: px, height: Math.round((px * h) / w) } })],
    }),
    CAP(caption),
  ];
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function TABLE(widths, header, rows, caption) {
  const scale = W / widths.reduce((a, b) => a + b, 0);
  const cw = widths.map((x) => Math.round(x * scale));
  cw[cw.length - 1] += W - cw.reduce((a, b) => a + b, 0);
  const cell = (t, i, head, keep) => new TableCell({
    borders, width: { size: cw[i], type: WidthType.DXA },
    shading: head ? { type: ShadingType.CLEAR, fill: "E8EEF7" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ keepNext: keep, children: runs(String(t), { size: 19, bold: head || undefined }), alignment: i > 0 && /^[\d.,×%<>~ –-]+( ms| s)?$/.test(String(t)) ? AlignmentType.RIGHT : AlignmentType.LEFT })],
  });
  const out = [new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: cw,
    rows: [new TableRow({ tableHeader: true, cantSplit: true, children: header.map((t, i) => cell(t, i, true, true)) }),
      ...rows.map((r, k) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false, k < rows.length - 1)) }))],
  })];
  out.push(caption ? CAP(caption) : new Paragraph({ spacing: { after: 120 }, children: [] }));
  return out;
}

const c = [];
// ------------------------------------------------------------------ title
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "High Performance Computing · Capstone project · Final report · December 2026", size: 19, color: "555555" })] }));
c.push(new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, children: [new TextRun("CPU and GPU Optimisation of Matrix Multiplication using OpenMP and CUDA")] }));
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "One matrix product measured on CPUs, GPUs and a TPU, and applied to player similarity and 3D scan alignment", size: 26, color: "333333" })] }));
c.push(P("Suraj Iyer, Mexson Fernandes, Rishabh Gupta", { alignment: AlignmentType.CENTER }));
c.push(P("Course: High Performance Computing", { alignment: AlignmentType.CENTER }));
c.push(new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "000000", space: 1 } }, spacing: { after: 200 }, children: [] }));

// ------------------------------------------------------------------ abstract
c.push(H1("Abstract"));
c.push(P("Dense matrix multiplication is the core operation of neural-network layers and much of scientific computing. Its arithmetic is fixed at 2N³ floating-point operations, so its speed depends on how the work is mapped to processors and how often each operand is reused before it leaves fast memory. We implemented the FP32 product C = A × B as a serial C++ loop, an OpenMP version, a basic CUDA kernel, a shared-memory tiled CUDA kernel and a two-GPU version, and validated every result against an FP64 reference."));
c.push(P("On a Kaggle host with two Tesla T4s, all 140 timed trials passed validation. The 16 × 16 tiled kernel was 1.51–2.25× faster than the basic kernel at every size, and a complete tiled offload at N = 2048 took 30.8 ms against 68.7 s for the serial loop. A second T4 helped most at N = 1024 (1.84×) and was slower than one T4 at N = 2048. Repeated on a Ryzen 9 7900X with an RTX 5060 Ti, the study gave near-linear OpenMP scaling to eight threads (7.3× at N = 1024) and a smaller tiling gain of 1.0–1.4×. Hardware counters on that GPU showed why: up to N = 2048 its caches already gave the basic kernel the same memory traffic as the tiled one. cuBLAS on the same card was five to nine times faster than our tiled kernel from N = 512 upward, and OpenBLAS on its CPU was eight to nine times faster than our best single-thread loop. On a Core i7-12700H, interchanging two loops made the serial code 23.3× faster at N = 1024, more than any thread count achieved on the original loop. A Cloud TPU v5 lite computed a resident FP32 product at N = 4096 in 4.7 ms."));
c.push(P("Two applications reuse the same kernels on real data. Re-ranking look-alike cricketers for an auction (36.2 GFLOP per refresh) fell from 52 s to 67 ms, and nearest-neighbour search for 3D scan alignment fell from 8.3 s to 10 ms per search. In both, the largest gains came from changing what is stored and reused. The measurements were taken on six machines, and every ratio in this report compares runs from one machine and one session."));

// ------------------------------------------------------------------ 1
c.push(H1("1. Introduction"));
c.push(P("The project asks one question: how much time can be saved on the same matrix product by changing only the execution mapping and the reuse of data? Each element of the result is Cᵢⱼ = Σₖ Aᵢₖ Bₖⱼ. Every implementation in the core study computes that sum in FP32 with the same order of additions, so differences in time come from memory access and parallel execution."));
c.push(P("The work proceeded in four stages, and the report follows them:"));
c.push(B("**Core study (Section 4).** Serial, OpenMP, basic CUDA, tiled CUDA and two-GPU tiled CUDA on square matrices from N = 256 to 2,048."));
c.push(B("**Follow-up experiments (Sections 5–7).** CPU loop order and cache blocking, CUDA tile width, and the same product on a Cloud TPU through JAX."));
c.push(B("**Applications (Sections 8–9).** Player similarity for the IPL auction from ball-by-ball data, and nearest-neighbour search inside Iterative Closest Point (ICP) alignment of 3D scans."));
c.push(B("**Synthesis (Sections 10–12).** What the results have in common, what they do not show, and how to reproduce them."));

// ------------------------------------------------------------------ 2
c.push(H1("2. Implementations"));
c.push(P("All matrices are stored row-major in contiguous FP32 arrays. Table 1 lists the kernels of the core study and the CPU follow-up. The application kernels are described in their own sections."));
c.push(...TABLE([18, 14, 68], ["Kernel", "Runs on", "How it computes the product"], [
  ["Serial ijk", "1 CPU core", "Three nested loops in i, j, k order. The inner loop reads B down a column, so successive reads are 4N bytes apart. This is the baseline."],
  ["OpenMP ijk", "CPU threads", "The same loop with static scheduling over output rows. Threads share A and B and write disjoint rows of C."],
  ["Serial / OpenMP ikj", "CPU", "Loops interchanged so the inner loop walks adjacent elements of B and C. The compiler can vectorise it."],
  ["Blocked ikj", "CPU", "The ikj loop inside b × b tiles (b = 16, 32, 64, 128) so three tiles stay in cache while they are reused."],
  ["Basic CUDA", "1 GPU", "One GPU thread per output element, in 16 × 16 thread blocks. Each thread reads its row of A and column of B from global memory."],
  ["Tiled CUDA", "1 GPU", "Each 16 × 16 block copies one tile of A and one of B into shared memory, synchronises, and reuses each operand 16 times before loading the next tile. Partial tiles are zero-filled."],
  ["Two-GPU tiled", "2 GPUs", "The host splits the output rows in two. Each GPU receives its rows of A and all of B, runs the tiled kernel, and returns its rows of C."],
  ["TPU (JAX)", "1 TPU chip", "jnp.matmul compiled by XLA, in three modes: FP32 with highest precision, the default precision, and native bfloat16."],
], "Table 1. Kernels compared on square matrices. The CUDA tile width is 16 except in the tile-width experiment of Section 6."));

// ------------------------------------------------------------------ 3
c.push(H1("3. Method"));
c.push(H2("3.1 Test platforms"));
c.push(P("The experiments ran on the hardware each team member could reach, so the results come from six machines (Table 2). We do not form ratios across machines. Section 10 places their throughputs on one chart for orientation only."));
c.push(...TABLE([15, 40, 25, 20], ["Platform", "Hardware and toolchain", "Experiment", "Date (2026)"], [
  ["Kaggle", "Intel Xeon 2.0 GHz, 4 logical CPUs; 2 × Tesla T4 (15 GB each). GCC 13.3, NVCC 13.0.88 for sm_75, both at -O3.", "Core study with two GPUs, Nsight Systems traces, Compute Sanitizer", "13 Nov"],
  ["Laptop CPU", "Core i7-12700H under Windows 11, one thread on each of 6 performance cores. GCC 15.1 at -O3.", "Loop order, blocking, OpenMP scaling, pointer-chase probe", "25 Nov"],
  ["Mac", "Apple M5, 10 cores (performance and efficiency) under macOS. Apple Clang 21 at -O3 with libomp.", "Loop order, blocking, OpenMP scaling to N = 2,048, pointer-chase probe", "25 Nov"],
  ["Laptop GPU", "GeForce RTX 3050 Ti Laptop (4 GB) under WSL2. CUDA 12.8.93, GCC 13.3.", "CUDA tile width", "25 Nov"],
  ["Colab", "AMD EPYC 7B13, 24 virtual CPUs; one TPU v5 lite chip. JAX 0.11.2.", "CPU kernels and TPU on identical inputs", "28 Nov"],
  ["Workstation", "Ryzen 9 7900X (16 logical CPUs visible in WSL2); GeForce RTX 5060 Ti (16 GB, sm_120). CUDA 13.4.", "Core study repeat, hardware counters, cuBLAS and OpenBLAS baselines, CPU scaling and monitoring; IPL and ICP applications", "29 Nov, 1 Dec, 3–4 Dec"],
], "Table 2. Where each result was measured."));
c.push(H2("3.2 Inputs and numerical validation"));
c.push(P("Inputs are generated from seed 42 with a Mersenne Twister, mapped to FP32 values in [−1, 1). A 64-bit hash of N, A and B identifies each input, and ratios are formed only between rows with the same hash. NumPy computes an FP64 reference from the stored FP32 inputs. A result R′ passes when every element is finite and |R′ − R| ≤ 0.001 + 0.001|R| against the reference R."));
c.push(P("Fixed cases require exact answers: [[1, 2], [3, 4]] × [[5, 6], [7, 8]] = [[19, 22], [43, 50]], and identity, zero and all-ones products. Random cases at N = 1, 17, 31, 33 and 257 exercise partial tiles and uneven row splits. In the core session 25 CTests, 39 Python tests and 45 independent checks (9 inputs × 5 kernels) passed. Compilers were not allowed to reorder or fuse floating-point operations: fast-math is off, CPU contraction is off and CUDA runs with fused multiply-add disabled. This keeps results comparable, and the comparison in Section 4.7 found no measurable cost on the GPU."));
c.push(P("Across the core sizes the largest elementwise error grew from 1.30 × 10⁻⁵ at N = 256 to 1.65 × 10⁻⁴ at N = 2048, and the relative Frobenius error from 2.89 × 10⁻⁷ to 8.11 × 10⁻⁷. These values were identical for the serial, OpenMP and CUDA kernels, as expected when the order of additions is the same."));
c.push(H2("3.3 What each clock includes"));
c.push(B("**CPU compute.** The multiplication and the completion of all threads, on the host steady clock."));
c.push(B("**GPU kernel (resident).** One kernel on inputs already on the device, timed with CUDA events."));
c.push(B("**GPU with copies.** Copy A and B to the device, run the kernel, copy C back and wait for completion, on the host clock. This is a separate execution from the resident one, so subtracting the two does not give a transfer time."));
c.push(B("**Excluded everywhere.** Allocation, context creation, reference generation, validation and file output."));
c.push(P("Each configuration of the core study ran one warm-up and five timed trials. We report the median and the interquartile range (IQR), speed-up as a ratio of medians, parallel efficiency as speed-up divided by threads, and throughput as 2N³ divided by the median time."));

// ------------------------------------------------------------------ 4
c.push(H1("4. Core results"));
c.push(P("Sections 4.1 to 4.3 report the frozen campaign of 13 November on the Kaggle host with two Tesla T4s. Section 4.4 compares it with two earlier Kaggle sessions. Section 4.5 repeats the single-GPU part on the workstation."));
c.push(P("At N = 2048 the serial loop took 68.73 s. One T4 running the tiled kernel returned the same product in 30.8 ms including copies, 2,229 times faster than this serial loop. At N = 256 the same ratio was 88. The ratio grows with N because the serial loop slows down faster than N³: its throughput falls from 1.27 GFLOP/s at N = 256 to 0.25 GFLOP/s at N = 2048 as B stops fitting in cache."));
c.push(...FIGURE("fig01_core_runtime.png", "Figure 1. Median time per product on the Kaggle host. CPU lines measure compute only. GPU lines include both input copies and the output copy. Bars span the first and third quartiles. Both axes are logarithmic."));
c.push(H2("4.1 OpenMP on four logical CPUs"));
c.push(...TABLE([10, 18, 18, 18, 18, 18], ["N", "Serial", "2 threads", "4 threads", "4-thread speed-up", "4-thread efficiency"], [
  ["256", "26.52 ms", "21.50 ms", "17.63 ms", "1.50×", "37.6%"],
  ["512", "234.05 ms", "99.43 ms", "84.95 ms", "2.76×", "68.9%"],
  ["1024", "3,067.44 ms", "1,288.90 ms", "4,583.02 ms", "0.67×", "16.7%"],
  ["2048", "68,730.66 ms", "42,641.32 ms", "41,244.24 ms", "1.67×", "41.7%"],
], "Table 3. Median CPU compute time on the Kaggle host. The configured 8-thread run exceeded the 4 CPUs allowed and was dropped."));
c.push(P("Threads helped most at N = 512. At N = 1024 two threads were fastest and four threads were slower than serial. The IQR of that four-thread run was 91 ms against a 3,294 ms gap to the two-thread median, so the slowdown is not noise, and it recurred in two earlier sessions (Section 4.4). This session collected no CPU counters, so we cannot say whether cache conflicts, memory bandwidth or the scheduling of four threads on shared virtual CPUs caused it. Section 5 shows that the loop order of this baseline limits it far more than the thread count does."));
c.push(H2("4.2 Shared-memory tiling on one T4"));
c.push(...TABLE([10, 22, 22, 22, 24], ["N", "Basic kernel", "Tiled kernel", "Basic / tiled", "Tiled throughput"], [
  ["256", "0.150 ms", "0.067 ms", "2.25×", "503 GFLOP/s"],
  ["512", "0.876 ms", "0.581 ms", "1.51×", "462 GFLOP/s"],
  ["1024", "6.352 ms", "3.934 ms", "1.61×", "546 GFLOP/s"],
  ["2048", "31.706 ms", "18.875 ms", "1.68×", "910 GFLOP/s"],
], "Table 4. Median resident kernel time over five CUDA-event measurements."));
c.push(P("The two kernels ran on the same GPU with the same inputs and acceptance test. The only change was staging operands in shared memory. Tiling won at every size and saved 12.8 ms per product at N = 2048. With copies included the gain at that size was 1.49× (46.05 ms to 30.84 ms), because the copies cost the same for both kernels."));
c.push(P("In a simple load-count model the basic kernel performs 0.25 FLOP per byte loaded from global memory, and the tiled kernel 3.98 at N = 2048, sixteen times more. The measured gain is 1.5–2.3×, far below sixteen. Caches already absorb part of the basic kernel's repeated reads, and the tiled kernel pays for two synchronisations per tile step. Kaggle denied the hardware-counter access that Nsight Compute needs, so physical memory traffic was not measured on the T4. Section 4.6 measures it on another GPU."));
c.push(...FIGURE("fig02_core_speedups.png", "Figure 2. Speed-ups within the Kaggle session. Left: serial time divided by OpenMP time. Middle: basic kernel time divided by tiled kernel time. Right: one-T4 time divided by two-T4 time, for resident inputs and with copies. Values above 1 favour the optimisation."));
c.push(H2("4.3 When a second GPU helps"));
c.push(...TABLE([10, 26, 14, 30, 14], ["N", "Resident, 1 T4 / 2 T4s", "Speed-up", "With copies, 1 T4 / 2 T4s", "Speed-up"], [
  ["256", "0.074 / 0.117 ms", "0.63×", "0.300 / 0.282 ms", "1.06×"],
  ["512", "0.590 / 0.483 ms", "1.22×", "1.456 / 1.052 ms", "1.38×"],
  ["1024", "3.945 / 2.144 ms", "1.84×", "6.541 / 4.035 ms", "1.62×"],
  ["2048", "18.888 / 22.340 ms", "0.85×", "30.838 / 29.753 ms", "1.04×"],
], "Table 5. Host time from dispatch until all output rows are complete."));
c.push(P("Two T4s reached 1.84× at N = 1024, which is 92% efficiency. At N = 256 the work is too small to repay the coordination. At N = 2048 the two devices finished their halves in 8.9 ms and 22.2 ms, and the slower one had an IQR of 7.3 ms against 0.4 ms for a single T4. The host has to wait for the slower device, so an equal split of rows did not give an equal split of time. The timings identify the slow device and do not explain it. An earlier session gave a different result at this size (Section 4.4)."));
c.push(P("Nsight Systems traced one two-GPU operation at N = 256. Each T4 received two input copies and returned one output copy, 1 MiB in total, of which 256 KiB is the second copy of B. The two kernels took 45 µs and 61 µs and did not overlap: the second started 584 µs after the first ended. At this size the devices effectively ran in sequence. No trace was captured at N = 1024, so overlap at the size where two devices helped remains unmeasured. A separate acceptance job on the same source passed 21 Compute Sanitizer checks."));

c.push(H2("4.4 Consistency across three Kaggle sessions"));
c.push(P("The same configurations had been run in two earlier Kaggle sessions on 7 November, one with a single T4 and one with two. Only their summary tables were kept; the raw trials, validation records and profiler captures are not available, so they are not verified evidence. They are still useful as a check on which results repeat (Table 6)."));
c.push(...TABLE([40, 20, 20, 20], ["Result", "7 Nov, one T4", "7 Nov, two T4s", "13 Nov (reported)"], [
  ["Serial, N = 1024", "3,063 ms", "3,047 ms", "3,067 ms"],
  ["OpenMP 4 threads, N = 1024", "4,413 ms", "4,598 ms", "4,583 ms"],
  ["Serial, N = 2048", "67.3 s", "88.3 s", "68.7 s"],
  ["Basic kernel, N = 1024", "9.255 ms", "7.854 ms", "6.352 ms"],
  ["Tiled kernel, N = 1024", "4.299 ms", "3.687 ms", "3.934 ms"],
  ["Basic / tiled kernel, N = 256", "2.55×", "2.32×", "2.25×"],
  ["Basic / tiled kernel, N = 512", "2.19×", "2.00×", "1.51×"],
  ["Basic / tiled kernel, N = 1024", "2.15×", "2.13×", "1.61×"],
  ["Basic / tiled kernel, N = 2048", "1.68×", "1.78×", "1.68×"],
  ["Two T4s vs one, with copies, N = 1024", "not run", "1.35×", "1.62×"],
  ["Two T4s vs one, with copies, N = 2048", "not run", "1.33×", "1.04×"],
], "Table 6. Medians from three Kaggle sessions with the same configuration. The 7 November columns come from retained summaries in docs/figures_1gpu and docs/figures_2gpu without raw evidence."));
c.push(P("Three things follow. First, the four-thread slowdown at N = 1024 appeared in every session, at 4.4 to 4.6 s against a serial time near 3.05 s. It is a property of this loop on that host and not an accident of one run."));
c.push(P("Second, the size of the tiling gain depends on the session. The tiled kernel won in every case, but the ratio ranged from 1.5× to 2.5×. The tiled kernel itself varied by up to 17% between sessions at N = 1024, while the basic kernel varied by 46%. A ratio taken from one session should be read with that spread in mind."));
c.push(P("Third, the two-GPU result at N = 2048 did not repeat: 1.33× in the earlier session and 1.04× in the reported one. Absolute times also moved, with the serial loop at N = 2048 taking 88 s in one session against 67 to 69 s in the others. Kaggle assigns hardware per session, and these differences set a floor on how finely its timings can be compared."));

c.push(H2("4.5 The core study repeated on the workstation"));
c.push(P("On 3 December the same source and configuration were run on the Ryzen 9 7900X and RTX 5060 Ti that host the applications. All 36 independent checks and all 140 trials of 28 configurations passed, with the same numerical errors as on Kaggle. The two-GPU variant was excluded because the machine has one GPU. Here the full thread sweep of 1 to 8 was available."));
c.push(...TABLE([9, 15, 15, 15, 15, 15, 16], ["N", "Serial", "8 threads", "8-thread speed-up", "Basic kernel", "Tiled kernel", "Tiled with copies"], [
  ["256", "9.50 ms", "1.88 ms", "5.06×", "0.072 ms", "0.071 ms", "0.313 ms"],
  ["512", "164.28 ms", "25.80 ms", "6.37×", "0.232 ms", "0.193 ms", "0.864 ms"],
  ["1024", "2,539.55 ms", "347.83 ms", "7.30×", "1.519 ms", "1.348 ms", "3.400 ms"],
  ["2048", "41,825.25 ms", "6,048.82 ms", "6.91×", "12.803 ms", "9.244 ms", "16.902 ms"],
], "Table 7. Median times on the workstation (GCC 10.5, CUDA 13.4, WSL2), five trials each."));
c.push(...FIGURE("fig17_ws_core.png", "Figure 3. Left: OpenMP speed-up of the ijk loop on the workstation. Middle: basic kernel time divided by tiled kernel time on the T4 and on the RTX 5060 Ti. Right: resident kernel throughput of both kernels on the RTX 5060 Ti."));
c.push(P("Two results differ from Kaggle. First, OpenMP scaled almost linearly on physical cores: 7.3× on eight threads at N = 1024 (91% efficiency) and 6.9× at N = 2048. The four-thread slowdown seen on Kaggle at N = 1024 did not appear, which points to that host's four shared virtual CPUs and not to the code. Even so, eight threads on the ijk loop at N = 2048 took 6.0 s, slower than one thread of the interchanged loop on the same machine (1.2 s, Section 5.3)."));
c.push(P("Second, shared-memory tiling gained much less on the newer GPU: 1.01× to 1.39× against 1.51× to 2.25× on the T4. The basic kernel already runs at 1.2–1.4 TFLOP/s here from N = 512 upward, so the repeated global-memory reads that tiling removes cost less on this card. With copies included the tiled kernel was slower than the basic one up to N = 1024 (3.40 ms against 2.69 ms) and faster only at N = 2048 (16.9 ms against 19.2 ms). The two scopes are separate executions run in a fixed order, and we cannot explain that reversal from the timings alone. Section 4.7 returns to it with a second session."));
c.push(P("A complete tiled offload at N = 2048 was 2,475 times faster than the serial loop on this machine and 358 times faster than eight OpenMP threads. Nsight Systems traced one operation per kernel at N = 1024: two uploads of 4 MiB each took 0.54–0.58 ms in total and the 4 MiB download 0.31–0.37 ms, so copies are of the same order as the 1.1–1.7 ms kernel. Compute Sanitizer cannot attach through the WSL2 driver. Nsight Compute did run on this host, and Section 4.6 reports its counters."));

c.push(H2("4.6 Hardware counters for the two kernels"));
c.push(P("Nsight Compute profiled one launch of each kernel at N = 1024 on the RTX 5060 Ti. Table 8 gives the counters from that first run, and a second run then extended them to five sizes and three tile widths."));
c.push(...TABLE([46, 27, 27], ["Counter at N = 1024", "Basic kernel", "Tiled kernel"], [
  ["Kernel duration under the profiler", "1.437 ms", "1.077 ms"],
  ["Achieved occupancy", "98.3%", "97.9%"],
  ["Registers per thread", "30", "40"],
  ["Shared memory per block", "0 bytes", "2,048 bytes"],
  ["L1 cache hit rate", "88.1%", "5.8%"],
  ["L2 cache hit rate", "98.1%", "98.0%"],
  ["Bytes transferred through the L2 cache", "508.6 MB", "510.0 MB"],
  ["DRAM throughput, share of peak", "1.4%", "2.6%"],
  ["Compute throughput, share of peak", "95.7%", "96.0%"],
  ["DRAM bytes read and written", "not reported on this device", "not reported on this device"],
], "Table 8. Nsight Compute counters on the RTX 5060 Ti, one profiled launch per kernel, 4,096 blocks of 256 threads on 36 multiprocessors."));
c.push(P("Three points follow. First, both kernels ran at full occupancy, about 47 of 48 possible warps per multiprocessor, so occupancy does not separate them at this tile width."));
c.push(P("Second, the two kernels moved almost exactly the same amount of data through the L2 cache: 509 MB and 510 MB. The load-count model of Section 4.2 predicts 537 MB for the tiled kernel (2N³ loads of 4 bytes, divided by the tile width of 16), close to the measurement. For the basic kernel it predicts 8.6 GB, seventeen times more than was measured. The basic kernel's L1 cache answered 88% of its loads, which left it with the same L2 traffic that explicit tiling achieves. Measured at the L2 cache, both kernels perform about 4.2 FLOP per byte."));
c.push(P("Third, DRAM was almost idle. The L2 hit rate was 98% for both kernels and DRAM throughput was 1–3% of its peak, so at N = 1024 the three matrices (12 MiB in total) were served from the L2 cache and neither kernel was limited by memory bandwidth. This is consistent with the small tiling gain on this card. The remaining difference, 1.33× under the profiler, comes from reading operands out of shared memory in place of L1 cache lookups, while both kernels keep the multiprocessors' memory pipeline about 96% busy."));
c.push(...FIGURE("fig19_ncu_sweep.png", "Figure 4. Nsight Compute counters for the basic and tiled kernels on the RTX 5060 Ti from N = 256 to 4,096, one profiled launch each. Left: share of L2 requests answered from the cache. Middle: DRAM throughput as a share of its peak. Right: memory throughput."));
c.push(P("Across sizes the pattern is the same for both kernels (Figure 4). Up to N = 2048 the L2 cache answers 92–99% of requests and DRAM runs at 1–5% of its peak. At N = 4096 the three matrices total 192 MiB. The L2 hit rate falls to 49%, and DRAM throughput rises to 35% of peak for the basic kernel and 57% for the tiled one. The traffic through L2 stays equal for the two kernels at every size: 34.6 GB each at N = 4096, against 34.4 GB predicted by the tiled load model."));
c.push(P("At N = 4096 the tiled kernel is 1.67× faster under the profiler (69.0 ms against 115.0 ms), the largest gain measured on this card. Both kernels need the same bytes, but the tiled kernel draws them at 253 GB/s and the basic kernel at 153 GB/s. A likely reason is the access pattern: a tile is loaded as rows of adjacent elements, while the basic kernel walks down a column of B. The counters do not isolate that cause. The basic kernel's L1 hit rate stays near 88% at every size, so its problem at N = 4096 is the cost of each miss and not their number."));
c.push(...TABLE([16, 22, 22, 20, 20], ["Tile width", "Kernel duration", "Bytes through L2", "Achieved occupancy", "Shared memory per block"], [
  ["8 × 8", "1.408 ms", "835 MB", "97.9%", "512 bytes"],
  ["16 × 16", "1.078 ms", "510 MB", "97.9%", "2,048 bytes"],
  ["32 × 32", "1.123 ms", "276 MB", "66.6%", "8,192 bytes"],
], "Table 9. Nsight Compute counters for the tiled kernel at N = 1024 with three tile widths on the RTX 5060 Ti."));
c.push(P("Tile width shows the trade-off between reuse and occupancy directly (Table 9). A 32-wide tile moves 46% less data through L2 than a 16-wide tile, but a block of 1,024 threads fills 32 of the 48 warps a multiprocessor can hold and a second block does not fit, so occupancy drops from 98% to 67% and the kernel is 4% slower. An 8-wide tile keeps full occupancy, moves 64% more data and is 31% slower. In unprofiled timing at N = 2048 the 16- and 32-wide tiles were within noise of each other (9.8 ms and 8.9 ms) and the 8-wide tile was slowest (11.3 ms)."));
c.push(P("These counters come from one launch per configuration, and this device did not report DRAM byte counts, so memory traffic is measured at the L2 cache."));
c.push(H2("4.7 Library baseline and GPU monitoring"));
c.push(P("To see how far the hand-written kernels are from current practice, the same products were run through cuBLAS SGEMM on the RTX 5060 Ti in a second session on 4 December, together with a repeat of the two kernels (Table 10). The cuBLAS results were not checked against the FP64 reference."));
c.push(...TABLE([9, 14, 14, 14, 17, 16, 16], ["N", "Basic kernel", "Tiled kernel", "cuBLAS", "Tiled / cuBLAS", "Tiled with copies", "cuBLAS with copies"], [
  ["256", "0.078 ms", "0.059 ms", "0.039 ms", "1.5×", "0.245 ms", "0.320 ms"],
  ["512", "0.238 ms", "0.205 ms", "0.038 ms", "5.4×", "0.778 ms", "0.489 ms"],
  ["1024", "1.478 ms", "1.123 ms", "0.176 ms", "6.4×", "2.348 ms", "1.289 ms"],
  ["2048", "11.397 ms", "9.802 ms", "1.136 ms", "8.6×", "17.620 ms", "5.331 ms"],
  ["4096", "114.989 ms", "69.063 ms", "8.764 ms", "7.9×", "93.014 ms", "29.118 ms"],
], "Table 10. Median of five trials on the RTX 5060 Ti, 4 December. Kernel columns are resident CUDA-event times. All project-kernel trials passed validation."));
c.push(...FIGURE("fig20_cublas.png", "Figure 5. The two project kernels and cuBLAS SGEMM on the RTX 5060 Ti. Left: resident kernel throughput. Right: complete operation including host copies."));
c.push(P("From N = 512 upward cuBLAS is five to nine times faster than the 16 × 16 tiled kernel. It reaches 15.7 TFLOP/s at N = 4096, about two-thirds of the card's published peak, against 2.0 TFLOP/s for the tiled kernel and 1.2 TFLOP/s for the basic one. The library uses register-level blocking and tuning for each architecture. The register-tiled application kernel of Section 8 recovers part of that difference and reaches 4.5 TFLOP/s on its own workload."));
c.push(P("Our kernels are compiled with fused multiply-add disabled so that GPU arithmetic matches the CPU kernels, and cuBLAS uses it. A separate run on 5 December measured what that choice costs. A second binary was built with fused multiply-add enabled, and both binaries timed the basic and tiled kernels at N = 512 to 4096, alternating at each size, five trials each. From N = 1024 upward the two builds differ by 1.4% or less in five of the six comparisons. The sixth, the tiled kernel at N = 4096, was 2.9% slower with fused multiply-add, with an interquartile range of 2.6 ms on 71 ms. At N = 512 the basic kernel was 20% slower with it and the tiled kernel 2% faster, on runs of about 0.2 ms. All 80 trials passed validation, and the largest error at N = 4096 was 3.6 × 10⁻⁴ without fused multiply-add and 3.8 × 10⁻⁴ with it. Disabling fused multiply-add therefore costs these kernels nothing measurable, and it explains none of the difference from cuBLAS. This agrees with the counters in Section 4.6: the kernels wait for operands, not for arithmetic."));
c.push(P("With copies included the gap narrows to 3.2–3.3× at N = 2048 and 4096, because both pay the same transfer. At N = 4096 the cuBLAS product itself is 8.8 ms of a 29.1 ms operation. Even with a library kernel, most of an offloaded product at this size is spent moving data."));
c.push(P("This second session also bears on Section 4.5. The tiling gain was 1.33×, 1.16×, 1.32× and 1.16× from N = 256 to 2048, against 1.01× to 1.39× the day before, and 1.66× at N = 4096. With copies the tiled kernel was faster at three sizes and slower at two, with no consistent order below N = 4096. The reversal noted in Section 4.5 is therefore within session-to-session variation."));
c.push(P("During these runs nvidia-smi logged the GPU every 200 ms. The card idled at 8–12 W and 41 °C. During the N = 4096 kernels it reached 101 W, 94% utilisation and 53 °C at a clock of 2.7 GHz. At that power the tiled kernel delivers roughly 20 GFLOP/s per watt and the basic kernel roughly 12. These are rough figures: the bursts last about a second, and other Windows processes held 11.8 GB of the card's memory throughout."));
c.push(...FIGURE("fig23_gpu_monitor.png", "Figure 6. Power draw and utilisation of the RTX 5060 Ti, sampled every 200 ms while the kernels of Table 10 and the cuBLAS baseline ran. The two tall bursts are the basic and tiled kernels at N = 4096."));

// ------------------------------------------------------------------ 5
c.push(H1("5. CPU follow-up: loop order, blocking and threads"));
c.push(P("The serial baseline reads B by columns. This experiment kept the matrices, precision and arithmetic fixed and changed only the order in which memory is visited. It ran natively on the Core i7-12700H with one thread per performance core, in two sweeps of five trials with the second sweep in reverse order. Table 11 reports the median of all ten trials. All 180 full-matrix checks passed."));
c.push(...TABLE([10, 15, 15, 15, 15, 15, 15], ["N", "ijk", "ikj", "Blocked 32", "Blocked 64", "Blocked 128", "ikj, 6 threads"], [
  ["256", "13.02", "2.53", "2.06", "2.00", "1.99", "0.80"],
  ["512", "182.92", "20.32", "22.82", "20.49", "17.29", "8.16"],
  ["1024", "3,467.30", "148.64", "176.04", "142.93", "138.72", "31.95"],
], "Table 11. Median time in milliseconds on the Core i7-12700H. The first five columns use one thread."));
c.push(...FIGURE("fig03_cpu_locality.png", "Figure 7. Left: one-thread time for three loop structures. Right: OpenMP speed-up at N = 1024, each line relative to its own serial run. The ijk line exceeds the ideal at 2 and 4 threads because the one-thread OpenMP build of ijk (2,782 ms) was itself faster than the serial build (3,467 ms)."));
c.push(P("Interchanging the two inner loops cut the serial time at N = 1024 from 3,467 ms to 149 ms, a factor of 23.3, with no extra memory and no threads. Six threads on the original ijk loop gave 5.3× (650 ms), which is still 4.4 times slower than serial ikj. Six threads on ikj reached 31.95 ms, 4.65× over serial ikj and 108× over the original baseline. Fixing the access pattern first and then adding threads gave both gains."));
c.push(P("Blocking helped less than expected. At N = 1024 the best block size (128) was 7% faster than plain ikj on one thread, and block 32 was slower. With six threads plain ikj was the fastest variant. The ikj loop is already sequential in B and C, so hardware prefetching does much of what blocking would do at these sizes."));
c.push(...FIGURE("fig04_cache.png", "Figure 8. Left: share of data references that miss a modelled 48 KiB L1 cache, from Cachegrind at N = 256. Right: median time for one dependent load in a randomised pointer chase, by working-set size, on three hosts."));
c.push(P("A cache simulation explains the direction of these results. Under Cachegrind with the laptop's L1 geometry, 56.4% of the ijk loop's data references missed L1, against 6.2% for ikj and 0.5–0.7% for blocks of 16 or 32. Blocks of 64 and 128 missed 9–10% because three such tiles no longer fit in a 48 KiB L1, yet they were the fastest in wall-clock time. A low L1 miss rate did not predict the fastest code here. The simulation omits L2, prefetching and other threads."));
c.push(P("The pointer-chase probe shows what a miss costs. On the laptop one dependent load took 1.7 ns in a 16 KiB working set, 4.0 ns in 256 KiB and 121 ns in 64 MiB, a 70-fold range. The ijk loop pays towards the upper end of that range on most reads of B once the matrix outgrows the caches."));
c.push(H2("5.1 More threads on a shared cloud host"));
c.push(P("The Colab host offered 24 virtual CPUs, so the same kernels ran there with up to 24 threads (three trials each). At N = 2048 the ikj loop took 1,519 ms on one thread, 372 ms on 4, 390 ms on 8, 597 ms on 16 and 885 ms on 24. The fastest configuration at that size was blocked 128 with 4 threads, 243 ms. Beyond 4–8 threads this virtual machine got slower. Several small-N runs also showed IQRs near 40 ms on sub-millisecond medians, which points to interference from the host. The lesson matches Table 3: the best thread count has to be measured on the machine that will run the job."));

c.push(H2("5.2 The same experiment on an Apple M5"));
c.push(P("A teammate repeated the locality study on an Apple M5 under macOS (Apple Clang 21 with libomp), extending it to N = 2048 and 8 threads. This campaign used three timed trials in a single sweep. All 360 trials passed validation with the same numerical errors as on the other platforms."));
c.push(...TABLE([10, 15, 15, 15, 15, 15, 15], ["N", "ijk", "ikj", "Blocked 64", "Blocked 128", "ikj, 4 threads", "ikj, 8 threads"], [
  ["256", "9.01", "1.02", "1.33", "0.99", "0.41", "0.34"],
  ["512", "81.22", "8.04", "11.79", "9.76", "2.86", "2.07"],
  ["1024", "1,078.75", "60.24", "102.81", "83.18", "19.69", "15.18"],
  ["2048", "11,316.65", "527.53", "905.89", "809.77", "173.18", "128.03"],
], "Table 12. Median time in milliseconds on the Apple M5, three trials each. The first four columns use one thread."));
c.push(...FIGURE("fig18_m5_locality.png", "Figure 9. Left: one-thread time for three loop structures on the Apple M5. Right: OpenMP speed-up at N = 2048, each line relative to its own serial run."));
c.push(P("The loop-order result holds on a different architecture and compiler. Interchange alone gave 8.8× at N = 256, 17.9× at N = 1024 and 21.5× at N = 2048. Blocking did not help here: from N = 512 upward every block size was slower than plain ikj, by 21% to 54% for block 128."));
c.push(P("Threads on the original ijk loop behaved badly at N = 2048. Two threads were slower than one (13.2 s against 11.3 s) and eight threads reached only 2.8×. The three trials of each agree closely, so the effect is repeatable, but no counters were collected to explain it. Threads on the ikj loop reached 3.0× on four threads and 4.1× on eight, 128 ms in total and 88 times faster than the serial ijk loop."));
c.push(P("The eight-thread figures need care. This processor has four performance cores and six efficiency cores, and macOS does not allow threads to be pinned. The per-worker records show the slowest worker taking 1.5 to 1.9 times as long as the fastest at eight threads in the smaller cases, which is what a static split of rows across unequal cores produces. The pointer-chase probe on this machine measured 1.7 ns, 3.9 ns, 8.3 ns and 67 ns per load at 16 KiB, 256 KiB, 4 MiB and 64 MiB (Figure 8)."));

c.push(H2("5.3 The workstation CPU: scaling, pinning, library baseline and monitoring"));
c.push(P("The locality kernels were also run on the Ryzen 9 7900X workstation on 4 December, with a monitor sampling every CPU twice a second. WSL2 exposed 16 logical CPUs. Each configuration used five trials, and a complete earlier run the same evening serves as a check. All trials passed validation."));
c.push(...TABLE([9, 14, 13, 13, 13, 13, 13, 12], ["N", "ijk", "ikj", "Blocked 64", "Blocked 128", "ikj, 8 threads", "ikj, 12 threads", "ikj, 16 threads"], [
  ["512", "185.32", "15.16", "15.87", "14.95", "3.53", "2.52", "9.38"],
  ["1024", "2,783.70", "128.44", "131.11", "174.75", "25.59", "18.81", "24.89"],
  ["2048", "40,725.72", "1,157.52", "1,135.02", "1,036.18", "180.55", "141.26", "152.18"],
], "Table 13. Median time in milliseconds on the Ryzen 9 7900X under WSL2 (GCC 10.5), five trials each. The first four columns use one thread."));
c.push(...FIGURE("fig21_ws_cpu.png", "Figure 10. Workstation CPU. Left: OpenMP speed-up at N = 2048, each line relative to its own serial run; the dotted line repeats ikj with threads pinned. Middle: weak-scaling efficiency of OpenMP ikj, with N grown so that the work per thread stays constant. Right: throughput at N = 2048 for our loops and for OpenBLAS."));
c.push(P("**Loop order and strong scaling.** Interchange gave 12× at N = 512, 22× at N = 1024 and 35× at N = 2048 on one thread. The ikj loop was fastest at 12 threads, and the processor has 12 physical cores: 141 ms at N = 2048, 8.2× over serial ikj and 288× over serial ijk. Sixteen threads were slower than twelve at every size. The ijk loop scaled further, to 12.8× on 16 threads, but that still left it at 3.2 s, nearly three times slower than one thread of ikj on the same machine."));
c.push(P("**Pinning.** Setting OMP_PROC_BIND=close and OMP_PLACES=cores changed little up to 12 threads, where the differences were inside the spread between runs. At 16 threads the pinned ikj run was 17% slower than the unpinned one in both runs (179 ms against 152 ms). Under WSL2 the virtual CPUs are not fixed to physical cores, so pinning inside the guest gives the scheduler less freedom without guaranteeing placement."));
c.push(P("**Weak scaling.** With the matrix grown so that each thread keeps the same amount of work (N = 1024 on one thread to N = 2580 on sixteen), the time should stay constant. It rose from 113 ms to 143, 160, 183, 217 and 426 ms, giving efficiencies of 79%, 71%, 62%, 52% and 27%. Throughput still grew to 119 GFLOP/s at 12 threads before falling at 16. The loss up to 12 threads is consistent with the limited memory bandwidth measured in Section 8, and the drop at 16 with threads sharing cores."));
c.push(...TABLE([10, 16, 16, 12, 18, 16, 12], ["N", "Serial ikj", "OpenBLAS, 1 thread", "Ratio", "OpenMP ikj, 12 threads", "OpenBLAS, 16 threads", "Ratio"], [
  ["512", "15.16 ms", "1.82 ms", "8.3×", "2.52 ms", "4.08 ms", "0.6×"],
  ["1024", "128.44 ms", "15.78 ms", "8.1×", "18.81 ms", "3.90 ms", "4.8×"],
  ["2048", "1,157.52 ms", "122.33 ms", "9.5×", "141.26 ms", "36.71 ms", "3.8×"],
  ["4096", "not run", "989.82 ms", "", "not run", "179.94 ms", ""],
], "Table 14. Our loops against OpenBLAS 0.3.34 called through NumPy on the same workstation, median of five. A ratio above 1 means the library is faster. OpenBLAS results were validated against FP64 (relative Frobenius error at most 4.1 × 10⁻⁷)."));
c.push(P("**Library baseline.** On one thread OpenBLAS ran at 136–148 GFLOP/s at every size, eight to nine times faster than our interchanged loop and about 93% of the 149 GFLOP/s this machine reached in a pure multiply-add loop. With 16 threads it reached 764 GFLOP/s at N = 4096 and was four to five times faster than our best OpenMP run at N = 1024 and 2048. At N = 512 its 16-thread run was slower than ours, because the product is too small to repay that many threads. The library gains come from hand-vectorised inner kernels, packing of operands and blocking for every cache level, none of which our loops attempt."));
c.push(...FIGURE("fig22_ws_cpu_monitor.png", "Figure 11. Workstation CPU monitoring at N = 2048. Left: involuntary context switches per run. Right: mean utilisation of the 16 logical CPUs while the ijk loop ran, against the share the thread count alone would occupy."));
c.push(P("**Monitoring.** Utilisation followed the thread count up to 12 threads and flattened at 83% for 16 (Figure 11). The machine was not idle: between runs the monitor saw about 10% utilisation from other processes, which is why one thread shows 17%. Involuntary context switches stayed in the hundreds up to 8 threads and then rose sharply, to 14,273 at 12 threads and 56,472 at 16 for the ijk loop, and from 44 to 1,347 for ikj. Once the thread count approaches the number of CPUs the benchmark competes with that background load, which fits the lost scaling at 16 threads. Peak memory was 84 MiB at N = 2048."));
c.push(P("Three planned measurements could not be taken on this host. WSL2 reported a constant clock of 4,691 MHz and no temperature sensors, and perf was installed but exited with an error and counted none of the eight requested events."));

// ------------------------------------------------------------------ 6
c.push(H1("6. GPU follow-up: tile width"));
c.push(P("The core study fixed the tile at 16 × 16. A separate sweep on the RTX 3050 Ti tested 8, 16 and 32 with matched inputs and full-matrix checks."));
c.push(...FIGURE("fig05_tile_sweep.png", "Figure 12. Resident kernel throughput of the tiled CUDA kernel on the RTX 3050 Ti, median of five trials.", 4.9));
c.push(P("Tile 16 was fastest at all three sizes: 3.74 ms at N = 1024 against 4.90 ms for tile 8 and 4.40 ms for tile 32. A wider tile reuses each loaded operand more often, but it also changes the block from 64 to 256 to 1,024 threads and the shared memory per block from 0.5 to 2 to 8 KiB. Fewer large blocks fit on each multiprocessor. The timings show the combined effect on this GPU. They do not separate reuse from occupancy on this laptop GPU. Section 4.6 does so on the RTX 5060 Ti."));

// ------------------------------------------------------------------ 7
c.push(H1("7. The same product on a TPU"));
c.push(P("A Cloud TPU is built around a matrix-multiply unit, so the same product can be handed to it without writing a kernel. In a Colab session the C++ CPU kernels and JAX on one TPU v5 lite chip ran on identical stored inputs from N = 256 to 4,096. TPU timings used two warm-up calls and five timed calls, each blocked until the result was ready."));
c.push(...FIGURE("fig06_tpu_runtime.png", "Figure 13. Median time per product on the Colab host. The best OpenMP run is the fastest of all thread counts and block sizes at each N. Serial ijk was not run at N = 4096."));
c.push(...TABLE([10, 22, 22, 22, 24], ["N", "With host copies", "Resident FP32", "Resident bfloat16", "FP32 throughput"], [
  ["256", "0.753 ms", "0.192 ms", "0.223 ms", "0.17 TFLOP/s"],
  ["512", "1.039 ms", "0.191 ms", "0.213 ms", "1.41 TFLOP/s"],
  ["1024", "2.684 ms", "0.252 ms", "0.196 ms", "8.53 TFLOP/s"],
  ["2048", "7.526 ms", "0.872 ms", "0.277 ms", "19.7 TFLOP/s"],
  ["4096", "31.050 ms", "4.736 ms", "0.962 ms", "29.0 TFLOP/s"],
], "Table 15. TPU v5 lite, one chip. FP32 uses the highest-precision setting."));
c.push(P("Three observations follow from Table 15 and Figure 13.", { keepNext: true }));
c.push(B("**Small products are bound by dispatch.** Resident time stays near 0.2 ms from N = 256 to 1,024 while the work grows 64-fold. Below roughly N = 1024 the call overhead dominates, and throughput figures at those sizes describe the software path."));
c.push(B("**Copies dominate the complete operation.** At N = 4096 the product with host copies took 31.1 ms and the resident product 4.7 ms, about 15% of it. The complete operation moves 128 MiB of inputs and 64 MiB of output through the host. At N = 2048 the complete TPU operation was still 32 times faster than the best CPU run on that host (7.5 ms against 243 ms)."));
c.push(B("**bfloat16 is faster and is a different computation.** At N = 4096 bfloat16 took 0.96 ms, about 143 TFLOP/s, five times the FP32 rate. Its relative Frobenius error was 2.7 × 10⁻³ and its largest elementwise error 0.39. The default precision mode gave 2.1 × 10⁻³. Neither would pass the tolerance applied to the C++ and CUDA kernels. Only the highest-precision FP32 mode is numerically comparable, with errors of 6.6 × 10⁻⁸ to 2.4 × 10⁻⁷."));
c.push(...FIGURE("fig07_tpu_throughput_error.png", "Figure 14. Left: TPU throughput by timing scope and precision. Right: relative Frobenius error against the FP64 reference for the C++ FP32 kernel and three TPU modes."));
c.push(P("The TPU notebook recorded errors and checked only that outputs were finite, so the pass flags in its CSV are weaker than those of the C++ harness. The comparison also differs in kind from Sections 4–6: the TPU runs a vendor-compiled routine, while the CPU and GPU numbers come from our hand-written loops. It shows what a matrix accelerator achieves on this product and is not a like-for-like kernel comparison."));

// ------------------------------------------------------------------ 8
c.push(H1("8. Application 1: look-alike players for the IPL auction"));
c.push(P("When a target player is sold to a rival during an auction, an analyst wants to know who plays most like that player and is still available, before the next lot. The answer depends on a lens such as the last three seasons or the death overs only, and each change of lens rebuilds the model. The engine builds a fingerprint for every batter and bowler from how they perform against each opponent, and the similarity between all pairs of players is the matrix product S = X Xᵀ of the fingerprint matrix with its transpose."));
c.push(P("The data is 6,675 T20 matches and 1.5 million balls from 12 competitions on Cricsheet. With the default five-season lens, X is 1,223 × 6,444 for batters and 1,074 × 7,338 for bowlers, and the two products cost 36.2 GFLOP per refresh. The target is interactive response: 1 s keeps a user's flow and 0.1 s feels instant (Nielsen, 1993)."));
c.push(...TABLE([34, 16, 16, 17, 17], ["Level", "GEMM", "Full refresh", "GEMM rate", "GEMM speed-up"], [
  ["L0 naive i-j-k, 1 core", "51,890 ms", "51,960 ms", "0.70 GFLOP/s", "1×"],
  ["L1 interchange i-k-j, 1 core", "1,569 ms", "1,640 ms", "23.1 GFLOP/s", "33×"],
  ["L2 cache-tiled, 1 core", "1,532 ms", "1,602 ms", "23.6 GFLOP/s", "34×"],
  ["L3 OpenMP + SIMD, 16 threads", "150.7 ms", "220.9 ms", "240 GFLOP/s", "344×"],
  ["L4 CUDA register-tiled, with copies", "19.3 ms", "89.4 ms", "1,877 GFLOP/s", "2,690×"],
  ["L5 CUDA symmetric, with copies", "10.2 ms", "66.7 ms", "3,547 GFLOP/s", "5,084×"],
], "Table 16. Default lens on the Ryzen 9 7900X and RTX 5060 Ti, median of five. L1–L5 reported zero relative error against L0. The L5 rate counts the full 36.2 GFLOP although L5 computes about half of it."));
c.push(...FIGURE("fig08_ipl_ladder.png", "Figure 15. Left: full refresh time by level, CPU levels in blue and GPU levels in orange, against the 1 s and 0.1 s response limits. Right: CUDA-event split of one GPU GEMM call with pageable and with pinned host memory."));
c.push(P("The ladder repeats the findings of the square-matrix study on a real workload. Loop interchange alone gave 33×. Cache tiling added almost nothing on one core. Threads and SIMD brought the refresh under 1 s, and the GPU brought it under 0.1 s."));
c.push(P("L4 uses a 64 × 64 shared-memory tile and computes a 4 × 4 group of outputs per thread, so each value read from shared memory feeds several accumulators held in registers. Its kernel alone runs at 4.5 TFLOP/s, yet more than half of the 19.3 ms call is copying. L5 uses the symmetry of S = X Xᵀ: it copies only X, reads the right-hand tile from X itself, and computes only tiles on or above the diagonal. That halves both the upload (9.7 ms to 4.6 ms) and the kernel time (8.0 ms to 4.3 ms). Pinned host memory halves the upload again, giving a 7.4 ms call."));
c.push(P("With the GPU the product is no longer the bottleneck. Of the 66.7 ms L5 refresh, 10.2 ms is the GEMM and about 56 ms is CPU-side preparation, mostly building the fingerprints. An earlier profile showed the fingerprint stage taking 76 of 114 ms because it reallocated four 31 MB matrices per refresh and filled the bowler matrix with long strides. Reusing the buffers and filling in blocks reduced it, and it is now the next target."));
c.push(...FIGURE("fig09_ipl_scaling_lenses.png", "Figure 16. Left: speed-up of the L3 product with thread count; WSL2 exposed 16 logical CPUs on a 12-core processor. Right: full refresh time for every preset lens with L5, labelled with the size of its product."));
c.push(P("The L3 product scaled to 6.5× on 8 threads and 8.4× on 16, an efficiency of 52%. The serial fraction estimated by the Karp–Flatt metric rises from 3% at 8 threads to 6% at 16, which indicates growing overhead and not a fixed serial part. A STREAM-style test on this machine measured 25.7 GB/s on one thread and only 31.9 GB/s on sixteen, so memory bandwidth barely grows with threads, and the last four threads share physical cores. L3 reached 240–320 GFLOP/s across runs, about a quarter of the 1,237 GFLOP/s the same machine reached in a pure multiply-add loop. OpenBLAS on the same machine reached 764 GFLOP/s on a square product (Section 5.3), so a library kernel would be roughly two to three times faster than L3 here, on a different matrix shape."));
c.push(P("With L5, seven of the eight preset lenses refresh within 0.1 s, including the 166 GFLOP all-time lens at 99 ms. The weighted recent-form lens takes 136 ms because its aggregation and feature stages are heavier. As a spot check of the output, the closest batting matches for V Kohli under the default lens were Tilak Varma (cosine 0.939) and TC Bruce (0.930). A fingerprint reflects outcomes against particular opponents with no adjustment for league strength, so the lists are a scouting shortlist and not a valuation."));
c.push(P("A second check asks whether the lists are stable when the lens changes, using the top five look-alikes of every player profiled under two lenses. Lenses that share most of their data agree well above chance: the five-season and recent-form lenses share 32% of names for batters and 35% for bowlers, about 75 times the overlap of random lists, and the five-season and last-three-seasons lenses share 23–25%. Lenses for different phases of play share almost nothing, 0.2–0.9%, which is the level of chance. The rankings therefore respond strongly to the lens. That is the intended behaviour for a phase-specific question, but it also means no single list should be read as a general statement about a player."));

c.push(H2("8.1 The war-room page"));
c.push(P("The engine's output feeds a self-contained web page for use in the auction room (Figure 17). The analyst picks the player just lost, chooses which lenses must agree, and filters by origin, IPL experience and last season played. Candidates are ranked by their summed cosine similarity across the selected lenses, and the coloured cells show each candidate's rank within each lens. Marking a player as bought or gone removes him from all later shortlists."));
c.push(...FIGURE("fig15_ui_war_room.png", "Figure 17. The auction war-room page with one target selected and four lenses required to agree. The refresh times shown on the lens chips are from the page build of 28 November and predate the improvements reported in Table 16.", 5.0));
c.push(H2("8.2 Where the refresh time goes"));
c.push(...FIGURE("fig14_ipl_stages_tiles.png", "Figure 18. Left: stages of one refresh for the three fastest levels; the non-GEMM stages were measured once in this run and are shared by all levels. Right: L3 GEMM time for each of 48 cache-tile shapes, grouped by tile length along the inner loop."));
c.push(P("With sixteen CPU threads the product is 68% of the refresh (150.7 of 220.9 ms). With L5 it is 15% (10.2 of 66.7 ms), and building the fingerprints is 73% (48.8 ms). Further GPU work on the product would now change the refresh time by a few milliseconds at most. The choice of CPU tile shape moved the L3 product between 122 ms and 175 ms across the 48 shapes tested, a factor of 1.4, with the best result from a short, wide tile of 16 × 64 × 2,048."));
c.push(P("Nsight Systems traces of L4 and L5 on the workstation, each covering four refreshes, confirm what the symmetric kernel changes (Table 17). Nsight Compute counters for both kernels are in Table 20: L5 halves the data moved through the L2 cache, at the price of 42% occupancy because each thread now uses 80 registers."));
c.push(...TABLE([44, 28, 28], ["Per refresh, from the trace", "L4 register-tiled", "L5 symmetric"], [
  ["Kernel", "sgemm_regtile", "ssyrk_regtile"],
  ["Thread blocks launched, batters / bowlers", "400 / 289", "210 / 153"],
  ["Median kernel duration, batters / bowlers", "4.27 / 3.71 ms", "2.17 / 2.06 ms"],
  ["Host-to-device copies", "4 copies", "2 copies"],
  ["Data uploaded", "120.9 MiB", "60.2 MiB"],
  ["Data downloaded", "10.1 MiB", "10.1 MiB"],
], "Table 17. Nsight Systems measurements on the RTX 5060 Ti for the default lens. L4 launches every 64 × 64 output tile (20 × 20 for batters). L5 launches only the tiles on or above the diagonal (20 × 21 / 2 = 210)."));

// ------------------------------------------------------------------ 9
c.push(H1("9. Application 2: aligning 3D scans"));
c.push(P("The IPL product has thousands of terms in each dot product and already runs well on CPU cores. The second application was chosen because it behaves differently. ICP aligns a new 3D scan to a model by repeating three steps: match each scan point to its nearest model point, solve for the best rigid motion, and move the scan (Besl and McKay, 1992). The matching step takes almost all of the time."));
c.push(P("For scan points Q and model points T, the squared distances are |q|² + |t|² − 2 q·t, so the distance matrix is a matrix product Q Tᵀ followed by a minimum over each row (Garcia et al., 2008). The inner dimension is 3. There is nothing to reuse along it, and a kernel that writes the distance matrix moves 4 bytes for every 8 operations, about 1 FLOP per byte. Such a kernel is limited by memory bandwidth on any processor."));
c.push(...TABLE([40, 15, 20, 15], ["Level", "Time", "Pairs per second", "Speed-up"], [
  ["L0 naive, 1 core", "8,273 ms", "1.5 G", "1×"],
  ["L1 GEMM rows, distances stored, 1 core", "11,698 ms", "1.1 G", "0.71×"],
  ["L2 fused and tiled, 1 core", "1,229 ms", "10.2 G", "6.7×"],
  ["L3 fused + OpenMP, 16 threads", "142 ms", "88 G", "58×"],
  ["L4 GPU, distances materialised", "295 ms", "42 G", "28×"],
  ["L5 GPU fused", "12.7 ms", "986 G", "652×"],
  ["L6 GPU fused + register blocking", "10.1 ms", "1,234 G", "816×"],
], "Table 18. One nearest-neighbour search of 100,052 scan points against 125,066 model points (Stanford dragon), 12.5 billion pairs, median of three. GPU times include copies. Every level returned the exact nearest neighbour on 2,048 sampled points checked in FP64."));
c.push(...FIGURE("fig10_icp_knn.png", "Figure 19. Left: time for one search by level. Right: time against cloud size with equal numbers of scan and model points, up to one million each."));
c.push(P("The literal matrix formulation was the slowest option on both processors. On the CPU, L1 was slower than the naive loop. On the GPU, L4 was twice as slow as sixteen CPU threads. L4 writes and re-reads about 100 GB of distances per search, and during its 277 ms of kernel time that is roughly 361 GB/s, about 80% of the card's published 448 GB/s memory bandwidth. Nsight Compute later measured 382 GB/s for the distance kernel, with DRAM at 87% of its peak and compute throughput at 38% (Table 20). The GPU was waiting for memory."));
c.push(P("Fusing the minimum into the product removes the stored matrix. Each thread block holds a tile of 256 model points in shared memory and each thread keeps its running minimum in a register. The arithmetic is unchanged and the time falls from 295 ms to 12.7 ms. L6 gives each thread four scan points, so one load from shared memory serves four distance evaluations, and reaches 10.1 ms. Copies are 0.5 ms of that because the model stays on the device and only the moving scan is uploaded. At one million points per cloud L6 took 0.76 s against 11.9 s for sixteen CPU threads. Brute force is not the best method at every size: in the notebook's sweep a SciPy k-d tree on the CPU overtook the fastest GPU kernel beyond 262,144 points per cloud. Those k-d tree timings were not retained as a data file."));
c.push(...FIGURE("fig11_icp_run.png", "Figure 20. Left: rotation error against the known motion at each ICP iteration on the dragon scene. Right: total time for a complete alignment on two scenes, by kernel, against a 1 s limit."));
c.push(P("A full alignment of the dragon scene converged in 42–44 iterations to 0.002° of the known rotation and took 0.58 s with L6, against 6.5 s on the CPU and 12.7 s with the materialised GPU kernel. The dragon scene is a scan aligned to a moved copy of itself, so the true motion is known."));
c.push(P("The second scene is a pair of real room scans from the Redwood dataset, 137,833 points aligned to 198,835. There is no ground truth for this pair. The dataset supplies a pose in its init.log file, and the run starts 5° and 5 cm away from it. A run stopped at a fixed 60 iterations ends 2.8° from that pose, but this figure is not an error. The run has not converged at 60 iterations, and the init.log pose is itself a rough alignment. The engine therefore runs until the residual stops changing and scores any pose without a reference: the share of scan points that have a model point within 2 cm, and the RMS distance of those points. The 2 cm threshold is the one used in the Open3D registration tutorial for the same pair (Zhou et al., 2018)."));
c.push(...TABLE([34, 17, 17, 16, 16], ["Pose", "Scan points within 2 cm", "RMS distance of those points", "Rotation from Open3D result", "RMS point shift from Open3D result"], [
  ["Start (5° and 5 cm from the init.log pose)", "14.9%", "10.2 mm", "–", "–"],
  ["Dataset init.log pose", "64.9%", "10.3 mm", "2.43°", "33.9 mm"],
  ["Our ICP, converged after 113 iterations", "93.7%", "6.4 mm", "0.07°", "1.3 mm"],
], "Table 19. Alignment quality on the Redwood pair at full size. The CPU kernel L3 and the GPU kernel L6 give the same figures. The last two columns compare each pose with the pose that Open3D publishes for its 2,000-iteration point-to-point run on the same pair, inverted because Open3D aligns the scans in the opposite direction. The Open3D figures are taken from its documentation and were not rerun."));
c.push(P("The converged alignment puts 93.7% of the scan within 2 cm of the model, against 64.9% at the init.log pose, and lowers the RMS distance of those points from 10.3 mm to 6.4 mm (Table 19). It agrees with an independent implementation: no scan point lands more than 2.0 mm from where Open3D's published result puts it. Open3D reports 62.1% of its 198,835 source points within 2 cm at 6.6 mm RMS, and our run reports 93.7% of 137,833 at 6.4 mm, which is about 123,500 and 129,200 matched points for the two directions. The trace shows why 60 iterations was too few. The share of scan points inside the 4 cm matching cut-off stayed between 67% and 77% from iteration 20 to iteration 60, then rose to 95% by iteration 80 as the scan left a partial alignment."));
c.push(P("All four kernels reach the same alignment on the workstation. L3 and L6 stop after 113 iterations and L4 and L5 after 118, and the four final poses give the same scores in Table 19. The complete alignment takes 2.6 s with L6, 4.0 s with L5, 56.6 s with sixteen CPU threads and 75.4 s with the materialised GPU kernel, so L6 is 22 times faster than the CPU and 29 times faster than L4. One L6 iteration costs 23 ms, of which the search is 20 ms. The room scan needs more than two and a half times as many iterations as the dragon and does not meet the 1 s mark in Figure 20."));

c.push(...FIGURE("fig16_ui_icp_viewer.png", "Figure 21. The interactive 3D viewer produced by the ICP notebook for the dragon scene, before the first iteration (left) and at iteration 40 (right). Grey points are the model. Orange points are the scan, which covers about 80% of the model."));

// ------------------------------------------------------------------ 10
c.push(H1("10. Findings"));
c.push(P("This section draws the experiments together. Figure 22 collects the main measurements from every platform, and the subsections state what the measurements support."));
c.push(...FIGURE("fig24_cross_platform_overview.png", "Figure 22. All platforms on common axes. A: CPU time against N for the serial ijk loop and the best OpenMP or library variant on each host. B: time per product on the GPUs and the TPU, resident and with copies. C: compute-only throughput of selected kernels; the bfloat16 TPU bar fails the FP32 tolerance. D: speed-ups measured on one host in one session. Panels A to C place different machines, sizes and sessions side by side for orientation and are not controlled comparisons."));
c.push(P("Panel C spans five orders of magnitude, from 0.25 GFLOP/s for the serial ijk loop on the Kaggle Xeon to 15.7 TFLOP/s for cuBLAS and 29 TFLOP/s for the TPU at full FP32 precision. Within that range the hand-written kernels form three groups: improved CPU kernels at 14–240 GFLOP/s, GPU kernels at 0.5–4.5 TFLOP/s, and the vendor libraries above both. Panel D holds the only ratios in this report that are controlled, because each compares two variants on the same host in the same session. Every loop-interchange bar is above 20×, every shared-memory tiling bar is below 2×, and the two-GPU bars fall on both sides of 1×."));
c.push(H2("10.1 Access order came before parallelism"));
c.push(P("On every CPU we tested, changing the loop order was worth more than adding cores to the original loop. Interchange alone gave 23× on the laptop at N = 1024, 18× on the Apple M5 at N = 1024 and 21× at N = 2048, 30× on the Colab host at N = 1024 and 43× at N = 2048, 33× on the workstation for the IPL product and 35× for its square product at N = 2048. Threads on the unimproved loop gave at most 12.8× (sixteen workstation threads, still slower than one thread of ikj), 5.3× on six laptop cores, 2.8× on eight Apple M5 cores and 1.7× on four Kaggle CPUs at N = 2048, and slowdowns at one size on both of those hosts. Threads applied after the interchange multiplied the gain: 108× in total on the laptop and 344× on the workstation."));
c.push(H2("10.2 Reuse paid where the bottleneck was"));
c.push(P("A 16-wide shared-memory tile gave 1.5–2.5× on a T4 across three sessions and 1.0–1.4× on the RTX 5060 Ti up to N = 2048, rising to 1.66× at N = 4096 once the data no longer fits in the L2 cache, and 16 was the best of three widths on the RTX 3050 Ti. On the RTX 5060 Ti the 16 × 16 tiled kernel reached 1.9 TFLOP/s on square matrices, and the counters in Section 4.6 show the basic kernel's L1 cache already absorbing 88% of its loads at N = 1024. Adding reuse in registers, with a larger tile and several outputs per thread, took the application kernel on the same GPU to 4.5 TFLOP/s on its own workload. On the CPU the same idea added only 7% on the laptop once the loop was sequential and made the Apple M5 slower, because prefetching already kept the caches supplied. Reuse helps when the processor is waiting for memory at that level of the hierarchy and adds overhead when it is not. The library sets the scale for what remains: cuBLAS on the same card ran at 15.7 TFLOP/s, about eight times the 16 × 16 tiled kernel. On the CPU, OpenBLAS was eight to nine times faster than our interchanged loop on one thread."));
c.push(...FIGURE("fig25_scaling_tile.png", "Figure 23. Left: parallel efficiency, speed-up divided by the number of threads or GPUs, for the interchanged loop on four hosts, the ijk loop on Kaggle and the two-GPU split. Right: resident throughput of the tiled CUDA kernel at three tile widths on two GPUs."));
c.push(P("**No host stayed efficient as workers were added.** On the workstation the interchanged loop at N = 2048 held 104% efficiency at two threads, 88% at four, 80% at eight, 68% at twelve and 47% at sixteen (Figure 23). At its fastest setting, twelve threads, it delivered the work of about eight. The laptop reached 78% at six threads and the Apple M5 fell from 90% at two threads to 52% at eight, where the added threads run on efficiency cores. The Colab virtual machine is the clearest case. It reports 12 cores and 24 hardware threads, and the loop scaled linearly to four threads at 372 ms. With 8, 16 and 24 threads it took 390 ms, 597 ms and 885 ms, so more threads made it slower. On Kaggle two threads gave 2.4× at N = 1024 and four threads gave 0.67×. The two-GPU split behaved the same way: 92% efficiency at N = 1024 and 42% at N = 2048. The thread count that minimises time has to be measured on each host, and using every available thread was never the best choice."));
c.push(P("**Eight-wide tiles lost everywhere, and 16 against 32 depends on the run.** The 8-wide tile was slowest in all three series of Figure 23. On the RTX 3050 Ti the 16-wide tile was 17% faster than the 32-wide tile, and on the RTX 5060 Ti at N = 1024 it was 3% faster. At N = 2048 the order reversed and the 32-wide tile was 10% faster. That reversal is not settled: the 16-wide tile took 9.8 ms in that session and 8.6 ms on 5 December, which is 2.0 TFLOP/s and above the 32-wide result."));
c.push(H2("10.3 The transfer decided the outcome as often as the kernel"));
c.push(P("A second T4 was slower than one at N = 2048 on resident inputs and level with it once copies were included. On the TPU, resident compute was about 15% of a complete N = 4096 operation. In the IPL trace (Table 17) the symmetric kernel halved the upload from 120.9 MiB to 60.2 MiB, which saved as much time as halving the arithmetic, and pinned memory halved the upload time again. The ICP kernels avoid most of the cost by keeping the model on the device: copies are 0.5 ms of a 10.1 ms search."));
c.push(...FIGURE("fig26_transfer_share.png", "Figure 24. Resident compute time as a share of the complete operation with host copies, for twelve accelerator configurations. The two times in each bar come from separate timed scopes.", 5.2));
c.push(P("**A faster kernel makes the transfer matter more.** For our own kernels the resident share rises with size, from 22–27% at N = 256 to 48–75% from N = 1024 upward (Figure 24). The library result shows what happens next. At N = 4096 on the RTX 5060 Ti the tiled kernel takes 69.1 ms of a 93.0 ms operation, a 74% share. cuBLAS computes the same product in 8.8 ms, but the complete operation still takes 29.1 ms, so compute is 30% and the copies are 70%. An eight-fold faster kernel made the complete operation 3.2 times faster. The TPU sits at the far end with 9% and 15%. Past this point the remaining gains are in the transfer: pinned memory, keeping operands on the device as the ICP kernels do, or sending less data as the symmetric IPL kernel does."));
c.push(H2("10.4 A roofline view of the kernels"));
c.push(...FIGURE("fig13_roofline.png", "Figure 25. Roofline plots for the workstation. Left: CPU roofs from the measured multiply-add peak and STREAM-style bandwidth, with the L3 product for each lens at its modelled intensity. Right: GPU roof from the card's published FP32 peak (23.7 TFLOP/s) and memory bandwidth (448 GB/s), with seven kernels placed from Nsight Compute counters. Each kernel is drawn twice at its measured throughput: a filled marker at FLOP per byte through the L2 cache, and an open marker at FLOP per byte of DRAM traffic. The dotted line is the best cuBLAS throughput measured on the card."));
c.push(P("The roofline model bounds throughput by the smaller of the compute peak and the product of arithmetic intensity and memory bandwidth (Williams et al., 2009). On the CPU, the tile model puts the L3 product near 14 FLOP per byte, left of the 16-thread ridge at 39. The bandwidth roof at that intensity is about 440 GFLOP/s, and the measured 164–319 GFLOP/s is 37–73% of it. The L3 kernel therefore sits in the bandwidth-limited region, which agrees with the flattening thread scaling in Figure 16. The CPU intensity is still a model, because no CPU counter tool produced data."));
c.push(P("The GPU panel uses measured values on both axes. Throughput is the operation count divided by the kernel duration that Nsight Compute recorded. Intensity is the operation count divided by measured bytes, at two levels. Bytes through the L2 cache include data that the cache served, so that intensity is a lower bound. DRAM bytes are the profiler's memory throughput multiplied by the duration, and this is the quantity the bandwidth roof applies to. For comparison, the load model alone places the three ICP kernels at 1, 128 and 254 FLOP per byte."));
c.push(P("Only one kernel is limited by memory. The stored-distance ICP kernel moves 0.26 GB of DRAM traffic in 0.69 ms, an intensity of 2.0 FLOP per DRAM byte, and its 783 GFLOP/s is 85% of the bandwidth roof at that intensity. Every other kernel has a DRAM intensity above 100 and lies under the flat part of the roof, so memory bandwidth does not bound it. Their distance to the compute peak differs widely. The core kernels at N = 2,048 reach 1.5 and 2.0 TFLOP/s, 6% and 9% of the published peak, with about 4 FLOP per L2 byte: each multiply-add still fetches an operand through the cache hierarchy. The register-tiled IPL kernels reach 4.5 TFLOP/s at 15 FLOP per L2 byte. The fused ICP kernels reach 9.5 and 11.6 TFLOP/s at 124 and 248 FLOP per L2 byte, which is 40% and 49% of the published peak and 60% and 74% of the 15.7 TFLOP/s that cuBLAS reached. Throughput rises with the L2-level intensity from one kernel family to the next, so reuse above the L2 cache, in shared memory and registers, is what separates them."));
c.push(...TABLE([27, 12, 12, 13, 12, 12, 12], ["Kernel", "Duration", "Bytes through L2", "FLOP per byte at L2", "DRAM, share of peak", "Compute, share of peak", "Achieved occupancy"], [
  ["IPL L4 register-tiled (batters)", "4.24 ms", "1.28 GB", "15.0", "10.2%", "89.7%", "83.9%"],
  ["IPL L5 symmetric (batters)", "2.15 ms", "0.64 GB", "15.1", "3.7%", "92.8%", "42.1%"],
  ["ICP L4 distance kernel (one chunk)", "0.69 ms", "1.39 GB", "0.4", "86.6%", "38.3%", "71.2%"],
  ["ICP L5 fused", "10.58 ms", "0.80 GB", "124", "0.7%", "82.2%", "83.3%"],
  ["ICP L6 fused + register blocking", "8.60 ms", "0.40 GB", "248", "0.5%", "78.4%", "35.0%"],
], "Table 20. Nsight Compute counters for the application kernels on the RTX 5060 Ti, first profiled launch of each. The IPL L5 intensity counts the half of the product that the kernel computes."));
c.push(P("Table 20 lists the counters behind the application points. The ICP load model predicted 0.78 GB and 0.39 GB of traffic for L5 and L6, and the counters show 0.80 GB and 0.40 GB, within 3%. The stored-distance kernel runs DRAM at 87% of its peak with compute at 38%, which is the memory-bound case. The fused kernels leave DRAM below 1% and run compute at about 80%, which is the compute-bound case. The counters also show the next limit for L6: one search launches only 25,088 threads, so occupancy is 35% and the card is not full."));

c.push(H2("10.5 A matrix formulation did not guarantee a fast program"));
c.push(P("Nearest-neighbour search written as a stored matrix product was the slowest version on both CPU and GPU. Keeping the same arithmetic and discarding the stored matrix made it 29 times faster on the GPU. Expressing a problem as a matrix product is useful only if the kernel that follows respects where the data has to go."));
c.push(H2("10.6 Planned and delivered"));
c.push(...TABLE([34, 50, 16], ["Planned in the proposal", "Delivered", "Status"], [
  ["Serial, OpenMP, basic CUDA and tiled CUDA kernels", "All four, plus two-GPU, loop-interchanged, cache-blocked and TPU variants", "Exceeded"],
  ["Seeded matrices N = 256–2,048, FP64 validation, fixtures and boundary sizes", "140 of 140 core trials accepted; 45 independent checks passed", "Met"],
  ["One warm-up and five timed trials, median and IQR", "Core study and IPL as planned; Colab CPU and ICP used three trials", "Partly"],
  ["CPU thread sweep 1–8", "1, 2, 4 and 8 on the workstation; also 1–4 on Kaggle, 1–6 on the laptop, 1–24 on Colab", "Met"],
  ["Separate kernel and transfer-inclusive GPU timing", "Reported for every GPU result", "Met"],
  ["perf for cache behaviour", "Absent on most hosts and returned no counters under WSL2; Cachegrind model and pointer-chase probe instead", "Substituted"],
  ["Nsight Systems", "Kaggle two-GPU trace; workstation traces of both kernels; IPL L4 and L5 traces", "Met"],
  ["Nsight Compute for memory bandwidth and occupancy", "Denied on Kaggle; measured on the workstation at five sizes, three tile widths and for the application kernels", "Met"],
  ["Compute Sanitizer", "21 checks passed on Kaggle", "Met"],
  ["Arithmetic intensity", "Analytic load model, checked against measured L2 traffic for the core and ICP kernels; roofline with measured CPU peaks and measured GPU traffic", "Met"],
  ["Reproducible code, raw data, plots, report", "Repository, evidence folders, figure script and this report", "Met"],
  ["Not planned", "Two applications on real data with user-facing output", "Added"],
  ["Not planned", "cuBLAS baseline and GPU power, utilisation and temperature logging", "Added"],
  ["Not planned", "Weak scaling, pinned-thread runs, OpenBLAS baseline and CPU monitoring on the workstation", "Added"],
], "Table 21. The proposal's commitments against what the project produced."));
c.push(H2("10.7 Practical guidance"));
c.push(B("Fix the memory access order of a loop before parallelising it, and measure the thread count on the target machine."));
c.push(B("On a GPU, time the complete operation as well as the kernel. Keep data resident where possible, use pinned memory for what must move, and exploit structure such as symmetry to move less."));
c.push(B("Check a second device against one device at the real problem size before adopting it."));
c.push(B("Store an intermediate matrix only if something reads it later. If the next step is a reduction, fuse it into the kernel."));
c.push(B("After a large speed-up, re-profile the whole pipeline. In the IPL refresh the product fell from 68% to 15% of the time and CPU-side preparation became the limit."));
c.push(P("For the applications, the practical result is that both now meet an interactive limit on one desktop GPU: 67 ms per auction refresh and 0.58 s for the dragon scan alignment. The harder room scan takes 2.6 s, against 57 s on sixteen CPU threads."));

// ------------------------------------------------------------------ 11
c.push(H1("11. Limitations"));
c.push(B("**Six machines.** No single machine ran everything. The workstation ran the single-GPU core study and both applications. The two-GPU, loop-order, tile-width and TPU experiments are on other machines."));
c.push(B("**A deliberately naive baseline.** Speed-ups over serial ijk describe that loop. Library baselines were measured on one machine only: OpenBLAS on the workstation CPU and cuBLAS on its GPU, the latter without numerical validation."));
c.push(B("**Few trials, fixed order, one seed.** The core study used five trials per configuration in a fixed order. Two earlier Kaggle sessions survive only as summaries without raw evidence. The Colab and Apple M5 CPU runs used three. Several conclusions, including the two-GPU result at N = 2048, rest on differences smaller than the spread."));
c.push(B("**Limited hardware counters.** Nsight Compute was denied counter access on Kaggle and ran only on the workstation, with one launch per configuration. That device did not report DRAM byte counts, so the DRAM traffic in Figure 25 is the reported memory throughput multiplied by the kernel duration. No CPU counter tool produced data: perf was absent on most hosts and returned no events under WSL2. CPU cache behaviour is therefore modelled with Cachegrind, and the CPU roofline intensity in Section 10.4 remains modelled. CPU utilisation and context switches were logged on the workstation only, where WSL2 exposes neither temperature nor a varying clock."));
c.push(B("**Redwood alignment.** The scene has no ground truth. Its quality is judged by the 2 cm overlap score and by agreement with poses published in the Open3D documentation, which we did not rerun."));
c.push(B("**Thread sweep.** The planned sweep of 1–8 threads ran on the workstation and the Colab host. Kaggle allowed 4 threads and the laptop study used 6."));
c.push(B("**Shared and virtual hosts.** Kaggle, Colab and WSL2 add scheduling noise that we could not control, the workstation carried a background load of about 10% of its CPUs during the CPU runs, and the laptop results may include thermal variation."));
c.push(B("**TPU validation.** The TPU notebook recorded errors without applying the acceptance tolerance, and its reduced-precision modes would fail it."));

// ------------------------------------------------------------------ 12
c.push(H1("12. Conclusion"));
c.push(P("With the arithmetic held fixed, the time for one matrix product varied by more than five orders of magnitude across the implementations and machines we tested. Within a single machine, the controlled changes gave 23× from loop order, up to 4.7× from six threads on a cache-friendly loop, 1.5–2.5× from shared-memory tiling on a T4, and at most 1.84× from a second GPU. Each of these depended on matrix size, and three of them reversed at some size."));
c.push(P("The applications showed the same pattern at larger scale: the decisive step was to stop moving or storing data that did not need to be moved or stored. Useful next steps are to repeat the core study with interleaved trial order, to collect CPU hardware counters on a native Linux host, and to close part of the gap to OpenBLAS and cuBLAS with vectorised inner kernels and register blocking."));

// ------------------------------------------------------------------ 13
c.push(H1("13. Reproducibility"));
c.push(P("The repository holds the source, the raw trial files and the scripts that produced every number here. All charts in this report are regenerated from the retained CSV files by one script, which needs only Python, NumPy and Matplotlib:"));
c.push(CODE("python docs/final_report/make_figures.py"));
c.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
c.push(...TABLE([30, 70], ["Result", "Raw evidence in the repository"], [
  ["Core study (Section 4)", "evidence/completion/kaggle-core/ (benchmark.csv, summary.csv, validation, profiler records); source commit ef6bcbc"],
  ["Earlier Kaggle sessions (Section 4.4)", "docs/figures_1gpu/, docs/figures_2gpu/ (summary tables and plots only; raw trials not retained)"],
  ["Core study on the workstation (Section 4.5)", "evidence/workstation-core-20261203/ (trial rows, summary, validation and the first Nsight Compute exports; source commit 402bc4d)"],
  ["GPU counters, cuBLAS and monitoring (Sections 4.6, 4.7, 10.4)", "evidence/workstation-gpu-extras-20261204/; collected by scripts/gpu_extras/run_gpu_extras.sh"],
  ["Workstation CPU scaling, OpenBLAS and monitoring (Section 5.3)", "evidence/workstation-cpu-extras-20261204/; collected by scripts/cpu_extras/run_cpu_extras.py"],
  ["CPU locality on the laptop (Section 5)", "evidence/cpu-locality/native-20261125/, cache-model.csv, dependent-loads.csv"],
  ["Apple M5 locality (Section 5.2)", "evidence/cpu-locality/apple-silicon-m5-20261125/, dependent-loads-apple-m5.csv"],
  ["Tile width (Section 6)", "evidence/gpu-tile-sweep/"],
  ["TPU and Colab CPU (Sections 5.1, 7)", "evidence/tpu-colab/; notebooks/Kaggle_HPC_CPU_vs_TPU.ipynb"],
  ["IPL application (Section 8)", "experiments/ipl_auction_matchups/; result tables in evidence/applications-workstation/ipl/ (commit b19792c)"],
  ["ICP application (Section 9)", "experiments/pointcloud_icp/; result tables in evidence/applications-workstation/icp/ (commit eec1a09); Redwood accuracy run and Open3D comparison in evidence/icp-redwood-accuracy-20261205/"],
  ["Fused multiply-add comparison (Section 4.7)", "scripts/gpu_extras/run_fmad_compare.sh; evidence/workstation-fmad-20261205/"],
], "Table 22. Where the evidence for each section lives. Large binary outputs (matrix dumps, profiler traces) are not tracked; the tables behind every figure are."));
c.push(P("To rebuild and test the core code on any Linux machine with a C++17 compiler:"));
c.push(CODE("cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=OFF"));
c.push(CODE("cmake --build build --parallel 4 && ctest --test-dir build --output-on-failure"));
c.push(CODE("python scripts/validate.py --binary build/matmul_bench --output-dir results/validation"));
c.push(CODE("python scripts/run_benchmarks.py --binary build/matmul_bench --config configs/core.json --output-dir results/core"));
c.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
c.push(P("On a host with an NVIDIA GPU and the CUDA Toolkit, the complete core study and its profiles are produced by:"));
c.push(CODE("cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=ON"));
c.push(CODE("cmake --build build-cuda --parallel && ctest --test-dir build-cuda --output-on-failure"));
c.push(CODE("python scripts/validate.py --binary build-cuda/matmul_bench --include-cuda --output-dir results/ws-validation"));
c.push(CODE("python scripts/run_benchmarks.py --binary build-cuda/matmul_bench --config configs/core.json --include-cuda --output-dir results/ws-core"));
c.push(CODE("python scripts/plot_results.py --input results/ws-core/benchmark.csv"));
c.push(CODE("python scripts/profile_project.py --binary build-cuda/matmul_bench --tools auto --output-dir results/ws-profiles"));
c.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
c.push(H2("Team contributions"));
c.push(...TABLE([25, 75], ["Member", "Contribution"], [
  ["Suraj Iyer", "Initial implementation of the benchmark: the serial, OpenMP, basic CUDA and tiled CUDA kernels, the command-line harness, the FP64 validation and the test suite. Kaggle workflow, GPU timing validation, scoped CUDA profiling and the two-T4 benchmark with its acceptance evidence. The CPU locality, OpenMP scaling and CUDA tile-width study on the laptop. Run guides, the earlier benchmark report and the presentation and viva slides."],
  ["Mexson Fernandes", "The two applications, IPL player similarity and ICP scan alignment, with their CPU and CUDA kernels. The Colab CPU and TPU benchmark and notebook. All workstation runs: the core study repeat, Nsight Compute counters, cuBLAS and OpenBLAS baselines, the fused multiply-add comparison and the CPU scaling and monitoring runs. Logical-core support for the Mac run script. This report, its figure and build scripts and the evidence folders."],
  ["Rishabh Gupta", "The two-GPU kernel and its integration into the harness, with the Kaggle runbooks and the one-GPU and two-GPU benchmark figures. The Apple M5 CPU locality study, its local run guide and evidence. Co-author of the TPU benchmark. The cross-platform evaluation charts in Figures 22 to 24 (scripts/plot_unified_overview.py)."],
], "Table 23. Contributions, compiled from the commit history of the submission-capstone branch (34 commits)."));

c.push(H1("References"));
[
  "P. J. Besl and N. D. McKay, “A method for registration of 3-D shapes,” IEEE Transactions on Pattern Analysis and Machine Intelligence, 14(2), 1992.",
  "S. Choi, Q.-Y. Zhou and V. Koltun, “Robust reconstruction of indoor scenes,” CVPR, 2015 (Redwood dataset).",
  "Cricsheet, ball-by-ball cricket data, cricsheet.org (Open Data Commons Attribution licence).",
  "V. Garcia, E. Debreuve and M. Barlaud, “Fast k nearest neighbor search using GPU,” CVPR Workshops, 2008.",
  "B. K. P. Horn, “Closed-form solution of absolute orientation using unit quaternions,” Journal of the Optical Society of America A, 4(4), 1987.",
  "A. H. Karp and H. P. Flatt, “Measuring parallel processor performance,” Communications of the ACM, 33(5), 1990.",
  "J. Nielsen, Usability Engineering, Academic Press, 1993.",
  "Stanford Computer Graphics Laboratory, The Stanford 3D Scanning Repository.",
  "S. Williams, A. Waterman and D. Patterson, “Roofline: an insightful visual performance model for multicore architectures,” Communications of the ACM, 52(4), 2009.",
  "Q.-Y. Zhou, J. Park and V. Koltun, “Open3D: a modern library for 3D data processing,” arXiv:1801.09847, 2018; ICP registration tutorial, open3d.org.",
].forEach((r) => c.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, children: runs(r, { size: 20 }), numbering: { reference: "ref", level: 0 }, spacing: { after: 60 } })));

const head = (size, before, after, color = "1F2A44") => ({ run: { font: FONT, size, bold: true, color }, paragraph: { spacing: { before, after }, keepNext: true } });
const doc = new Document({
  creator: "HPC capstone team", title: "CPU and GPU Optimisation of Matrix Multiplication using OpenMP and CUDA",
  styles: {
    default: {
      document: { run: { font: FONT, size: 22 } },
      title: { run: { font: FONT, size: 44, bold: true, color: "1F2A44" }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      heading1: head(30, 320, 120), heading2: head(24, 220, 100),
    },
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 250 } } } }] },
    { reference: "ref", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "[%1]", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 560 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Matrix multiplication with OpenMP and CUDA · page ", size: 17, color: "777777" }), new TextRun({ children: [PageNumber.CURRENT], size: 17, color: "777777" })] })] }) },
    children: c,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log("wrote", OUT, b.length); });
