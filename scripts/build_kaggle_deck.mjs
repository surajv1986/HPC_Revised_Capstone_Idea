// OPTIONAL maintainer tool: regenerates artifacts/Kaggle_HPC_Run_and_Profile.pptx.
// It depends on a private presentation runtime (HPC_ARTIFACT_RUNTIME / HPC_PRESENTATIONS_SKILL)
// that is not part of this repository, so it is NOT needed to build, run, validate, plot or
// reproduce any result. The committed .pptx is the deliverable; edit it directly if needed.
import fs from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const home = process.env.USERPROFILE || process.env.HOME;
const runtimeRoot = process.env.HPC_ARTIFACT_RUNTIME || path.join(home, '.cache/codex-runtimes/codex-primary-runtime/dependencies');
const skill = process.env.HPC_PRESENTATIONS_SKILL || path.join(home, '.codex/plugins/cache/openai-primary-runtime/presentations/26.1025.11240/skills/presentations');
const runtimeEntry = path.join(runtimeRoot, 'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs');
if (!existsSync(runtimeEntry) || !existsSync(path.join(skill, 'container_tools/artifact_tool_utils.mjs'))) {
  console.error('Presentation runtime not found. This optional script only regenerates the committed runbook deck;\n' +
    'set HPC_ARTIFACT_RUNTIME and HPC_PRESENTATIONS_SKILL if you have it, otherwise edit the .pptx directly.');
  process.exit(2);
}
process.env.RUNTIME_NODE_MODULES = path.join(runtimeRoot, 'node/node_modules');
const { Presentation, PresentationFile, FileBlob } = await import(pathToFileURL(path.join(runtimeRoot, 'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const { finalizePresentation } = await import(pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')).href);
const build = path.join(root, 'build-deck');
const finalPath = process.env.HPC_PPTX_OUTPUT || path.join(root, 'artifacts/Kaggle_HPC_Run_and_Profile.pptx');
const draftOnly = process.argv.includes('--draft-only');
await fs.mkdir(build, { recursive: true });
await fs.mkdir(path.dirname(finalPath), { recursive: true });

const C = { ink:'#17324D', text:'#233A50', muted:'#526779', blue:'#1465A8', teal:'#007C83', pale:'#F3F6F9', rule:'#D8E2EB', white:'#FFFFFF' };
const FONT='Arial', MONO='Consolas';
const sources = {
  kaggle:'https://docs.nvidia.com/datascience/deployment/26.10/platforms/kaggle/index.html',
  env:'https://github.com/Kaggle/docker-python',
  profiler:'https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__PROFILER.html',
  nsys:'https://docs.nvidia.com/nsight-systems/UserGuide/index.html',
  ncu:'https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html',
  permissions:'https://developer.nvidia.com/ERR_NVGPUCTRPERM',
  sanitizer:'https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html',
  cuda13:'https://developer.nvidia.com/blog/whats-new-and-important-in-cuda-toolkit-13-0/',
  ncuSupport:'https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/gpu-support.html',
  nsysInstall:'https://docs.nvidia.com/nsight-systems/InstallationGuide/index.html',
  repo:'https://github.com/surajv1986/HPC_Revised_Capstone_Idea',
};
const p=Presentation.create({slideSize:{width:1280,height:720}});
const tableSlides=[];
const content=[];

function text(slide, str, x,y,w,h,size=26,opts={}) {
  const s=slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:opts.fill||'none',line:{fill:'none',width:0}});
  s.text=str;
  s.text.style={typeface:opts.mono?MONO:FONT,fontSize:size,color:opts.color||C.text,bold:!!opts.bold,verticalAlignment:'top',autoFit:'none',wrap:opts.nowrap?'none':'square',insets:opts.insets??0,lineSpacing:opts.lineSpacing||1.16};
  return s;
}
function slide(title, subtitle='', notes='', options={}) {
  const s=p.slides.add();s.background.fill=C.white;
  const n=p.slides.items.length;
  text(s,title,58,40,1160,n===1?150:90,n===1?60:43,{bold:true,color:C.ink});
  if(subtitle)text(s,subtitle,60,n===1?215:136,1150,64,25,{color:C.muted});
  text(s,String(n).padStart(2,'0'),1160,670,60,25,16,{color:C.muted});
  s.speakerNotes.text=notes;
  content.push({slide:n,title,subtitle,notes});
  return s;
}
function code(s,lines,y=220,h=300,size=22) {
  const value=Array.isArray(lines)?lines.join('\n'):lines;
  if(value.split('\n').some(x=>x.length>93))throw Error(`Command exceeds 93 columns: ${value}`);
  text(s,value,60,y,1160,h,size,{mono:true,fill:C.pale,insets:18,lineSpacing:1.12});
}
function note(s,str,y=595,h=70){text(s,str,60,y,1155,h,24,{color:C.muted});}
function prose(s,items,y=225,gap=87,size=28){items.forEach((item,i)=>text(s,item,60,y+i*gap,1145,gap-12,size));}
function table(s,headers,rows,widths,top=225,height=345,size=24){
  const values=[headers,...rows];
  const t=s.tables.add({rows:values.length,columns:headers.length,left:60,top,width:1160,height,columnWidths:widths,values});
  t.styleOptions={headerRow:false,bandedRows:false};
  t.borders.assign({style:'solid',fill:C.rule,width:1});
  for(let r=0;r<values.length;r++)for(let c=0;c<headers.length;c++){
    const cell=t.getCell(r,c);cell.fill=r===0?C.ink:(r%2===0?C.pale:C.white);
    cell.text.style={typeface:FONT,fontSize:size,bold:r===0,color:r===0?C.white:C.text,verticalAlignment:'middle',insets:12,autoFit:'none',wrap:'square'};
  }
  tableSlides.push(p.slides.items.length);
  return t;
}

{
 const s=slide('Matrix multiplication on Kaggle','Run commands, validation and profiling',`Prepared 29 October 2026. Source code: ${sources.repo}. This runbook describes executable project tooling. A live Kaggle session must establish actual GPU execution and profiler permissions.`);
 text(s,'C++17 + OpenMP + CUDA',60,330,1140,80,40,{color:C.blue,bold:true});
 text(s,'A practical runbook for the three-member capstone team',60,435,1140,80,31);
 text(s,'29 October 2026',60,575,1140,40,25,{color:C.muted});
}
{
 const s=slide('Implementation and verification status','The four kernels now build and validate on a real local GPU.',`Verified locally: Ubuntu 24.04 under WSL2; NVIDIA RTX 3050 Ti Laptop GPU, 4096 MiB, driver 610.60; CUDA 12.8.93; GCC 13.3; CMake 3.28.3. All 13 CTests, 20 Python tests and 36 independent full-matrix NumPy cases passed across all four variants. The complete local core campaign passed 28 configurations and 140 measured trials, and generated five plots. Nsight Systems 2026.5.1 captured both kernels at N=1024 with exactly one kernel and three copies in each operation range, with stats exports. Nsight Compute 2025.1.1 reported ERR_NVGPUCTRPERM for both variants. Compute Sanitizer 12.8 could not initialize the WDDM debugger environment, so no sanitizer-clean claim follows. No driver/security settings were changed. Kaggle has not been executed in a live allocated session. Source: local project evidence and ${sources.repo}`);
 table(s,['Area','Implementation','Verification'],[
  ['CPU kernels and common harness','Serial and OpenMP','13 CTests and 20 Python checks passed'],
  ['CUDA kernels','Basic and 16x16 tiled','Real GPU build and CUDA tests passed'],
  ['Kaggle workflow','Notebook and helper scripts','Live Kaggle session still to run'],
  ['Profiling workflow','Kernel/operation capture modes','Local Nsight timeline verified; other checks blocked'],
 ],[310,350,500],225,360,23);
 note(s,'Local WSL2: 36 NumPy cases and 140 core trials passed. Counters/sanitizer remain restricted. Live Kaggle still to run.',608,54);
}
{
 const s=slide('Four controlled implementations','Every version computes the same row-major FP32 square product C = A x B.',`Source: project code and original project proposal. No library GEMM is substituted for a student kernel. ${sources.repo}`);
 table(s,['Version','Implementation','Controlled comparison'],[
  ['V0','Serial C++, ijk loops','CPU reference timing baseline'],
  ['V1','OpenMP, static row ownership','Serial compute / OpenMP compute'],
  ['V2','Basic CUDA, one output per thread','Baseline GPU kernel'],
  ['V3','CUDA shared-memory tiling, 16x16','Basic kernel / tiled kernel'],
 ],[160,540,460],225,350,25);
 note(s,'The core study excludes model training, Kubernetes, MPI and multi-GPU execution.',607,55);
}
{
 const s=slide('Kaggle notebook setup','Create a private notebook and choose an available GPU accelerator.',`Kaggle GPU setup, quota and environment guidance: ${sources.kaggle}. GPU availability varies by account/session. Do not assume a fixed device type, CPU allocation or weekly quota.`);
 prose(s,[
  'Settings > Accelerator > an available GPU. Prefer T4 or newer when offered.',
  'Keep the notebook and source input private for this private repository.',
  'Use notebooks/Kaggle_HPC_Runbook.ipynb for the complete executable workflow.',
  'Stop the GPU session after saving the evidence archive.',
 ],230,88,29);
}
{
 const s=slide('Private source upload','Upload hpc_source.zip as a private Kaggle input, then attach it to the notebook.',`Source ZIP packaging is provided by scripts/package_source.py. Input paths under /kaggle/input are read-only. Work from /kaggle/working. The GitHub repository is private, so an unauthenticated git clone is not the default route. Never paste a personal access token into a notebook. ${sources.repo}`);
 code(s,[
  '# On the laptop, from the project folder',
  'python scripts/package_source.py --output artifacts/hpc_source.zip',
  '',
  '# In Kaggle, use the notebook source-upload cell.',
  '# It locates /kaggle/input/**/hpc_source.zip and extracts to:',
  '# /kaggle/working/HPC_Revised_Capstone_Idea',
 ],225,290,23);
 note(s,'The source ZIP excludes Git data, downloaded tools, build folders and result directories.',570,75);
}
{
 const s=slide('Notebook directory and result path','Run this Python cell once after extracting the source ZIP.',`Use persistent %cd for notebook working-directory changes. !cd affects only a shell subprocess. Subsequent %%bash cells use HPC_RUN_DIR inherited from the Python notebook process.`);
 code(s,[
  'from pathlib import Path',
  'from datetime import datetime, timezone',
  'import os',
  '%cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")',
  'RUN_DIR = Path("/kaggle/working") / f"hpc_run_{stamp}"',
  'os.environ["HPC_RUN_DIR"] = str(RUN_DIR)',
  'print(RUN_DIR)',
 ],220,330,23);
 note(s,'Choose a new run path for each campaign. The runner rejects existing output directories.',586,65);
}
{
 const s=slide('Environment preflight','The doctor command saves the actual tools, device and CPU allowance.',`Environment image source: ${sources.env}. GPU runtime availability does not establish nvcc compiler availability. Check actual command results rather than the CUDA compatibility version printed by nvidia-smi.`);
 code(s,[
  '%%bash',
  'set -euo pipefail',
  'cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'python scripts/kaggle_run.py doctor \\',
  '  --output-dir "$HPC_RUN_DIR/preflight"',
 ],225,245,24);
 note(s,'Inspect GPU name/compute capability, nvcc, g++, CMake, allowed CPUs, nsys, ncu and sanitizer. Missing or denied tools remain explicit in the saved records.',530,110);
}
{
 const s=slide('GPU and compiler compatibility','The helper detects the actual GPU architecture. Avoid hardcoding the laptop target 86.',`CUDA compatibility: ${sources.cuda13}. CUDA 13 removed offline compilation for architectures below compute capability 7.5. A P100 is Pascal (6.0), so CUDA 13 cannot compile its native target. A P100 needs CUDA 12.9 or earlier. Current Nsight Compute support ${sources.ncuSupport} and Nsight Systems support ${sources.nsysInstall} exclude older Pascal profiling, so a T4 or newer is preferred when offered. Do not reconfigure hosted driver policy.`);
 table(s,['Observed condition','Action'],[
  ['nvcc missing','Use a runtime with a supported CUDA development toolkit'],
  ['Unsupported target, e.g. P100 + CUDA 13','Choose a compatible GPU/toolkit combination'],
  ['Several GPUs visible','This project uses one device, device 0'],
  ['Few permitted CPU cores','Keep only thread counts within the process allowance'],
 ],[470,690],225,345,25);
 note(s,'Current Nsight tools favour T4 or newer. A P100 may require older compatible tools.',607,55);
}
{
 const s=slide('Release build and CTest','The helper configures a real CUDA build and runs the project tests.',`Project source: CMakeLists.txt and scripts/kaggle_run.py. The default build directory is build-kaggle. No CPU simulation substitutes for a CUDA kernel.`);
 code(s,[
  '%%bash',
  'set -euo pipefail',
  'cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'python scripts/kaggle_run.py build \\',
  '  --output-dir "$HPC_RUN_DIR/build"',
 ],225,240,24);
 note(s,'Pass gate: successful compilation and CTest, including cuda_correctness. Save compiler flags and the detected GPU architecture.',530,110);
}
{
 const s=slide('Independent numerical validation','Validate full output matrices before accepting performance results.',`Project validation compares manual/structured fixtures exactly and mixed-sign random outputs with independent NumPy FP64 matmul. It covers N=1,17,31,33,257 and all four implementations. Numerical rule: abs(error) <= 1e-3 + 1e-3*abs(reference), plus finite-value checks.`);
 code(s,[
  '%%bash',
  'set -euo pipefail',
  'cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'python scripts/kaggle_run.py validate \\',
  '  --output-dir "$HPC_RUN_DIR/validation"',
 ],225,240,24);
 note(s,'A failed check stops acceptance. Save the 2x2 fixture, zero/identity/ones tests and odd-size results.',530,100);
}
{
 const s=slide('Pilot experiment','Use the short pilot to catch setup and scaling problems.',`Project pilot profile: N=64,128,256; OpenMP threads 1,2,4 subject to allowance; one warmup and three measured trials. All four variants run in the same session. The helper regenerates plots only from successful validated trials.`);
 code(s,[
  '%%bash',
  'set -euo pipefail',
  'cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'python scripts/kaggle_run.py pilot \\',
  '  --output-dir "$HPC_RUN_DIR/pilot"',
 ],225,240,24);
 note(s,'Inspect pilot/benchmark/benchmark.csv and pilot/benchmark/plots. This feasibility run uses three trials, so keep it separate from final results.',530,110);
}
{
 const s=slide('Final benchmark campaign','The frozen core profile uses one warmup and five measured trials.',`Core config: configs/core.json. Sizes 256,512,1024,2048; threads 1,2,4,8 only when permitted; CUDA tile 16. Maximum grid 28 configurations/140 measured trials, reduced when the process CPU allowance excludes thread settings. CPU/GPU baselines must share the same host/session.`);
 code(s,[
  '%%bash',
  'set -euo pipefail',
  'cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'python scripts/kaggle_run.py core \\',
  '  --output-dir "$HPC_RUN_DIR/core"',
 ],225,240,24);
 note(s,'Keep the same input seed, FP32 precision, tolerances and compiler flags. Profile in separate runs.',530,110);
}
{
 const s=slide('Saved outputs and comparisons','Each campaign preserves the evidence behind its plots.',`Project output contract: raw benchmark.csv; per-run commands/logs, matrix.json, C.f32, validation and compiler/device metadata; source and binary SHA256; one NumPy FP64 reference per input. Summary reports median and IQR. Ratios require matching N, seed, input hash, tolerances and timing scope.`);
 table(s,['Artifact','Use'],[
  ['benchmark/benchmark.csv','Raw validated trial records'],
  ['benchmark/plots/summary.csv','Medians, IQR, GFLOPS and named speedup baselines'],
  ['benchmark/references and runs','Input identity, FP64 reference and computed outputs'],
  ['metadata, commands and logs','Hardware, toolchain, source/binary identity and failures'],
 ],[455,705],225,345,24);
 note(s,'Values below 1 mean slowdown. The report should explain these measurements without hiding them.',607,60);
}
{
 const s=slide('Timing scopes','The benchmark and profiling modes answer different questions.',`CPU timing uses a monotonic host clock. GPU kernel timing uses CUDA events with resident inputs. GPU transfer-inclusive timing uses a separate execution with H2D, kernel, D2H and completion. Setup/reference/validation stay outside benchmark compute measurements. Profile mode writes no benchmark rows.`);
 table(s,['Scope','Includes','Valid comparison'],[
  ['CPU compute','Multiply and OpenMP completion','Serial / OpenMP'],
  ['GPU kernel','Resident-input kernel launch','Basic / tiled kernel'],
  ['GPU operation','H2D + kernel + D2H + completion','Serial / GPU operation'],
  ['Setup/reference','Preparation and allocation','Reported separately'],
 ],[245,500,415],225,350,24);
 note(s,'Kernel and operation timings use separate executions. Their difference is not a direct transfer-only measurement.',607,65);
}
{
 const s=slide('Profiling tools in Kaggle','Tool installation and permission checks determine the evidence you can collect.',`Official guides: Nsight Systems ${sources.nsys}; Nsight Compute ${sources.ncu}; counter permissions ${sources.permissions}; Compute Sanitizer ${sources.sanitizer}. Never assume hosted Kaggle permissions allow CPU/GPU hardware counters.`);
 table(s,['Tool','Evidence','Kaggle condition'],[
  ['CUDA events / host clock','Runtime and throughput','Built into this project'],
  ['Nsight Systems (nsys)','Copies, kernels and API timeline','CLI/CUPTI must be available'],
  ['Nsight Compute (ncu)','Memory traffic, throughput, occupancy','Supported GPU and counter access'],
  ['Compute Sanitizer','Memory, races and barriers','Tool must support allocated GPU'],
  ['Linux perf','CPU samples or permitted counters','Host kernel permissions apply'],
 ],[295,480,385],225,375,22.5);
}
{
 const s=slide('Optional Nsight Systems CLI setup','Example for a compatible Linux x86_64 runtime with notebook Internet enabled.',`Verified official package: https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64/NsightSystems-linux-cli-public-2026.5.1.161-3889610.deb . SHA256: 61829db6392e5c293ada1319df86a97c3356bc810335a1975cb551fcfe3eca08. This exact package was extracted and its version command ran on local Ubuntu 24.04/WSL2. A live Kaggle environment must still verify platform/tool compatibility and tracing permissions. This only extracts user-space files; no sudo, system driver change or host security modification. For Nsight Compute use an installed CLI or a compatible official standalone package. Helpers discover this writable user-space location.`);
 code(s,[
  '%%bash',
  'set -euo pipefail',
  'BASE=https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64',
  'PKG=NsightSystems-linux-cli-public-2026.5.1.161-3889610.deb',
  'SHA=61829db6392e5c293ada1319df86a97c3356bc810335a1975cb551fcfe3eca08',
  'curl -fL "$BASE/$PKG" -o /kaggle/working/nsys.deb',
  'echo "$SHA  /kaggle/working/nsys.deb" | sha256sum -c -',
  'dpkg-deb -x /kaggle/working/nsys.deb \\',
  '  /kaggle/working/hpc-tools/nsys',
 ],215,350,21.5);
 note(s,'Run preflight again in a new output path. Extraction does not grant GPU counter or trace permissions.',590,65);
}
{
 const s=slide('Automated profiling campaign','The helper records each command, exit code and capture status.',`Project helper scripts/profile_project.py probes optional tools, logs unavailable/permission-denied/failed outcomes, and stores instrumented outputs separately from benchmark.csv. A skipped or denied profiler is not a successful bottleneck diagnosis.`);
 code(s,[
  '%%bash',
  'set -euo pipefail',
  'cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'python scripts/profile_project.py \\',
  '  --binary build-kaggle/matmul_bench \\',
  '  --output-dir "$HPC_RUN_DIR/profiles" --tools all',
 ],225,275,23);
 note(s,'Use the following slides for direct commands and interpretation. Keep all profiler runs outside final timing trials.',550,95);
}
{
 const s=slide('Nsight Systems operation timeline','Capture transfers and one multiplication inside the CUDA profiler API range.',`Nsight Systems CLI: ${sources.nsys}. CUDA profiler control: ${sources.profiler}. --sample=none and --cpuctxsw=none avoid requesting CPU sampling/context-switch privileges. --profile-scope operation captures H2D, one kernel, D2H and completion. Reference, warmup and validation are outside the range.`);
 code(s,[
  '%%bash',
  'cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'nsys profile --trace=cuda --sample=none --cpuctxsw=none \\',
  '  --capture-range=cudaProfilerApi --capture-range-end=stop \\',
  '  -o "$HPC_RUN_DIR/tiled-timeline" \\',
  '  ./build-kaggle/matmul_bench --variant cuda-tiled --n 1024 \\',
  '  --profile-only --profile-scope operation --warmup 1 --repeats 1 \\',
  '  --output-dir "$HPC_RUN_DIR/timeline-output"',
 ],215,325,22);
 note(s,'Repeat with cuda-basic and new output names. Inspect H2D/D2H copies, launch gaps and kernel duration.',575,75);
}
{
 const s=slide('Nsight Compute kernel counters','Profile the resident kernel so data-copy costs do not enter the captured range.',`Nsight Compute CLI: ${sources.ncu}. Hardware counter permissions: ${sources.permissions}. Profile mode uses a live CUDA context before cudaProfilerStart. Requested memory/occupancy/launch sections support the tiling hypothesis. Available sections and metrics vary by installed version and device. Use ncu --list-sections to check. Pascal/P100 may need an older supported profiler. Nsight Compute can replay a launch to collect metrics; final runtime comes from separate uninstrumented trials.`);
 code(s,[
  '%%bash',
  'cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'ncu --profile-from-start off --set basic \\',
  '  --section MemoryWorkloadAnalysis --section Occupancy \\',
  '  --section LaunchStats -o "$HPC_RUN_DIR/tiled-counters" \\',
  '  ./build-kaggle/matmul_bench --variant cuda-tiled --n 1024 \\',
  '  --profile-only --profile-scope kernel --warmup 1 --repeats 1 \\',
  '  --output-dir "$HPC_RUN_DIR/counters-output"',
 ],220,325,22.5);
 note(s,'Repeat for cuda-basic. Save denied-counter logs. Nsight Compute may replay kernels, so final timing uses separate uninstrumented runs.',575,80);
}
{
 const s=slide('Compute Sanitizer checks','Use an odd matrix size to exercise partial tiles and block barriers.',`Compute Sanitizer docs: ${sources.sanitizer}. Run memcheck before racecheck/synccheck. --error-exitcode 99 makes a tool finding fail automation. Sanitizer runs establish correctness, not performance.`);
 code(s,[
  '%%bash',
  'set -euo pipefail',
  'cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'for tool in memcheck racecheck synccheck; do',
  '  compute-sanitizer --tool "$tool" --error-exitcode 99 \\',
  '    ./build-kaggle/matmul_bench --variant cuda-tiled --n 33 \\',
  '    --warmup 0 --repeats 1 \\',
  '    --output-dir "$HPC_RUN_DIR/sanitizer-$tool"',
  'done',
 ],215,350,22);
 note(s,'The automated helper also checks the basic kernel and records logs. A missing tool is an unresolved check.',595,55);
}
{
 const s=slide('CPU profiling and hosted restrictions','Use available samples or counters, and state exactly what they cover.',`Linux perf permissions depend on the host kernel. Process-wide statistics include setup/reference/validation, so they do not establish FP32 kernel cache traffic. The helper records optional perf failures. A sampling capture can attribute time to multiply_serial/multiply_openmp when supported.`);
 code(s,[
  '%%bash',
  'cd /kaggle/working/HPC_Revised_Capstone_Idea',
  'perf record -e cpu-clock:u -g \\',
  '  -o "$HPC_RUN_DIR/cpu-samples.data" -- \\',
  '  ./build-kaggle/matmul_bench --variant serial --n 1024 \\',
  '  --warmup 1 --repeats 1 --output-dir "$HPC_RUN_DIR/cpu-profile"',
  'perf report --stdio -i "$HPC_RUN_DIR/cpu-samples.data"',
 ],220,300,22.5);
 note(s,'If perf is unavailable or denied, record that outcome. Do not claim measured CPU cache misses.',560,90);
}
{
 const s=slide('Local profiling outcomes and Kaggle gates','Keep local observations and future Kaggle evidence separately labeled.',`Local evidence collected 29 October 2026 on RTX 3050 Ti/Ubuntu 24.04/WSL2. Nsight Systems 2026.5.1 completed operation-range captures and stats for basic and tiled CUDA at N=1024; each capture contains exactly one kernel and three copies. Nsight Compute 2025.1.1 failed with ERR_NVGPUCTRPERM for both variants. Compute Sanitizer 12.8 failed debugger initialization in the WDDM environment. Those outcomes establish neither counter results nor sanitizer cleanliness. NVIDIA counter permission guidance: ${sources.permissions}. No host driver/security changes were made. Kaggle support remains conditional on its own live preflight and collection attempts.`);
 prose(s,[
  'Local Nsight timeline: both variants at N=1024 captured one kernel and three copies.',
  'Local counters: permission denied. Sanitizer: debugger initialization unsupported.',
  'Kaggle must still verify tool availability, supported GPU and collection permissions.',
  'Runtime improvements alone do not prove a cache, bandwidth or occupancy bottleneck.',
 ],225,92,28);
}
{
 const s=slide('Evidence archive and download','Archive the whole run directory before stopping the Kaggle session.',`Project archive includes raw trial CSV, configuration, validation, source/binary identity, profiler statuses/captures, plots, compiler/device metadata and logs. Download the archive from notebook output. Kaggle output persistence guidance: ${sources.kaggle}`);
 code(s,[
  'import shutil',
  'archive = shutil.make_archive(',
  '    f"/kaggle/working/hpc_kaggle_evidence_{stamp}",',
  '    "zip", root_dir=RUN_DIR)',
  'print(archive)',
 ],225,240,24);
 note(s,'Save a notebook version and download the ZIP. A teammate should reproduce the build and regenerate plots from the saved CSV.',530,110);
}
{
 const s=slide('Three-member handoff and completion gates','Finish the executable workflow first, then close the evidence gaps.',`Planning assumes a one-month project begun 26 October 2026. Confirm the official course deadline/rubric. Source docs/TEAM_PLAN.md lists detailed ownership and independent reviews.`);
 table(s,['Member','Ownership','Completion evidence'],[
  ['A','CPU, build and thread scaling','Fresh Release build and CPU result review'],
  ['B','CUDA, sanitizer and profiling','Real GPU tests plus interpreted captures'],
  ['C','Validation, plots and report','Matched final CSV and independent reproduction'],
 ],[150,500,510],225,280,25);
 note(s,'Full project completion needs all four variants passing, final five-trial results, an evidenced bottleneck and a reproducible report/demo. Reserve the final days for repairs.',550,100);
}

await fs.writeFile(path.join(build,'content.json'),JSON.stringify(content,null,2));
const candidate=path.join(build,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
for(const [i,s] of p.slides.items.entries()){
 const png=await p.export({slide:s,format:'png',scale:1});
 await fs.writeFile(path.join(build,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
if(draftOnly){console.log(JSON.stringify({candidate,slides:p.slides.items.length,rendered:build}));}
else{
 const result=await finalizePresentation({
  workspaceDir:root,candidatePath:candidate,finalPath,
  pythonExecutable:path.join(runtimeRoot,'python/python.exe'),
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...tableSlides.flatMap(n=>['--require-native-table-slide',String(n)])],
  requiredNativeTableOwnerSlides:tableSlides,
  fontPolicy:{basis:'design',families:[FONT,MONO]},verifyArtifactToolImport:true,
  receiptPath:path.join(build,path.basename(finalPath)+'.validation.json'),
 });
 const final=await PresentationFile.importPptx(await FileBlob.load(finalPath));
 for(const [i,s] of final.slides.items.entries()){
  const png=await final.export({slide:s,format:'png',scale:1});
  await fs.writeFile(path.join(build,`final-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
 }
 console.log(JSON.stringify({finalPath,slides:p.slides.items.length,result}));
}
