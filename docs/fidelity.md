• That's the fundamental epistemological problem of pre-silicon performance modeling. You're right — without actual silicon, you can never know with 100% certainty. But chip arch
  itects get around this by using multiple independent validation anchors and checking for internal consistency.

  Here's how you build confidence in a simulator when you don't have a chip to measure:

  1. Published silicon results (the closest thing to ground truth you have)
  ─────────────────────────────────────────────────────────────────────────

  You do have some real hardware data — just not your hardware. The design doc already points to this:

  ┌─────────────────────┬──────────────────────────────────────────────────────┬────────────────────────────────────────────────────────────────────────────────────────┐
  │ Chip                │ Published                                            │ What to check                                                                          │
  ├─────────────────────┼──────────────────────────────────────────────────────┼────────────────────────────────────────────────────────────────────────────────────────┤
  │ Eyeriss (ISCA 2016) │ 33.6 frames/sec @ 278 mW, 67.2 GOP/s peak on AlexNet │ Your SystemC eyeriss.json should predict throughput within ~20% of 33.6 fps equivalent │
  │ Tesla Dojo          │ Various HotChips papers                              │ Can validate memory hierarchy bandwidth claims                                         │
  │ Groq TSP            │ Published ResNet-50 latencies                        │ Can validate deterministic scheduling assumptions                                      │
  └─────────────────────┴──────────────────────────────────────────────────────┴────────────────────────────────────────────────────────────────────────────────────────┘

  Right now your project has exactly one validation point (eyeriss.json). That's not enough. You need a suite of published architectures:
  • Small PE arrays (Eyeriss, 168 PEs)
  • Medium arrays (Google TPU-like, 256–1024 PEs)
  • Large arrays (Dojo-like, thousands of PEs)
  • Different dataflows (weight-stationary, output-stationary, row-stationary)
  If your SystemC model is within 20% of all of them, you gain confidence it's not just a lucky fit to one point.

  2. Cross-check against cycle-accurate RTL simulation
  ────────────────────────────────────────────────────

  In a real chip startup, you don't go straight from TLM to silicon. The flow is:

  SystemC TLM  →  RTL simulation  →  FPGA prototype  →  Silicon
       ↑                ↑                 ↑              ↑
     fast           medium            slower          real
     (~ms)          (~hours)          (~days)         (~weeks)

  The RTL simulation is the "gold standard" pre-silicon. It's too slow to run thousands of DSE points, but you can run 10–20 representative configs and check that SystemC is with
  in ~10% of RTL. Your TLM model is explicitly not cycle-accurate, so some divergence is expected, but it should be systematic and bounded.

  For this project, since you don't have RTL, you could:
  • Write a simple cycle-accurate Python reference for a single PE + memory transaction and verify SystemC matches it for small configs.
  • Or use an open-source RTL like Timeloop/Accelergy or MAESTRO as a cross-check.
  3. Internal consistency checks (sanity checks that don't need silicon)
  ──────────────────────────────────────────────────────────────────────

  These are "if the model is wrong, these relationships will be obviously broken":

  ┌────────────────────────┬───────────────────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┐
  │ Check                  │ Expected behavior                                         │ Current SystemC status                                          │
  ├────────────────────────┼───────────────────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────┤
  │ Latency ∝ 1/Frequency  │ Doubling PE freq should ~halve latency (if compute-bound) │ ✅ Likely holds                                                 │
  │ Latency ∝ Workload ops │ 2× ops should → ~2× latency (if same parallelism)         │ ⚠️ Need to verify                                                │
  │ Memory stall ∝ 1/BW    │ Doubling DRAM BW should ~halve memory stalls              │ ⚠️ Unknown                                                       │
  │ NoC stall ∝ array size │ Larger meshes should have higher average hop count        │ ✅ Holds by construction                                        │
  │ Roofline upper bound   │ SystemC should never exceed roofline throughput           │ ❌ Currently roofline is above SystemC (~30% gap is suspicious) │
  └────────────────────────┴───────────────────────────────────────────────────────────┴─────────────────────────────────────────────────────────────────┘

  That last one is key. The roofline model is an upper bound — it assumes perfect utilization, infinite buffer size, zero scheduling overhead. SystemC should be below roofline, b
  ut not by 30% for a well-designed architecture. A 5–15% gap is normal (scheduling, control overhead). A 30% gap suggests the SystemC model is missing something important (data
  reuse, pipelining) or counting cycles incorrectly.

  4. Sensitivity analysis
  ───────────────────────

  Run SystemC while sweeping one parameter at a time and check the slope makes physical sense:

  for dram_bw in [32, 64, 128, 256]:
      result = run_simulation(config_with_dram_bw=dram_bw)
      # Memory-bound configs: latency should scale as 1/dram_bw
      # Compute-bound configs: latency should be flat

  If you see non-monotonic behavior or impossible curves (e.g., adding PEs increases latency on a compute-bound workload), the model has a bug.

  5. Ablation studies
  ───────────────────

  Strip the model down to components and verify each one independently:

  Test 1: PE array only (infinite memory BW, zero NoC latency)
          → Should match analytical compute_cycles exactly

  Test 2: PE + Memory (zero NoC latency)
          → Should match a simple memory-bandwidth-limited model

  Test 3: Full system
          → Should be slightly worse than Test 2 (NoC adds overhead)

  If Test 1 doesn't match the analytical formula, your PE cycle counting is wrong. Fix that before adding memory/NoC complexity.

  ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

  Bottom line
  ───────────

  ▌ "How would we know we got the model right?"

  You can't know perfectly. But you can know with high confidence if you:

  1. ✅ Validate against multiple published chips (not just Eyeriss)
  2. ✅ Cross-check with a cycle-accurate reference for small cases
  3. ✅ Enforce internal consistency (roofline bound, sensitivity curves, ablation tests)
  4. ✅ Keep the modeling fidelity explicit in the error budget:
     Surrogate MAPE vs SystemC:   < 15%   (Phase 2 goal)
     SystemC vs RTL/published:    < 20%   (validation anchor)
     RTL vs Silicon:              < 10%   (foundry/PDK uncertainty)
     ---------------------------------------------------------
     Total expected error:        ~30-40% vs real silicon
  If you're targeting Series A/B startups, being within 2× of reality is often good enough for architecture exploration — but only if you know where the error comes from and don'
  t pretend your surrogate is more accurate than it is.

  Does that framing make sense for what you're building?

