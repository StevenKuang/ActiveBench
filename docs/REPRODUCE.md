# Reproducing the paper results

Choose the question you want to answer.

| Question | What you need | First step |
| --- | --- | --- |
| Can I recompute Table 1? | Checkout and Python | [Read the saved scores](#table-1) |
| What happens in one new 300 s flight? | GPU setup and evaluation data | [Run a campaign](#evaluation-data) |
| Can I evaluate my own agent? | An external factory and its environment | [Use the example catalog](../examples/README.md#evaluate-a-method) |
| How did RAUM deliver sensor data in the paper? | The two repositories | [RAUM reproduction](https://github.com/StevenKuang/RAUM/blob/main/docs/INSTALL.md#score-a-flight) |

## Table 1

From the repository root, run

```bash
python3 scripts/paper_results.py
python3 scripts/paper_results.py --scene apartment_1 --level d3
```

The CLI equivalent is `activebench results`. Both commands read the same
[CSV](../results/paper.csv). They check all **648 slots** before filtering.
Six GAVIS slots lack valid scores. Each method has three passes over 24
scene and level combinations. The table averages valid scores within each
pass, then reports the mean and sample standard deviation of the pass means.

For example, the RAUM row should give 72/72 valid flights, 21.09 ± 0.16 dB
common PSNR and 59.1 ± 1.5% coverage. Its deadline PSNR is 15.96 dB.
[All rows and column definitions](../results/README.md)

## Evaluation data

A new scored flight needs the [GPU setup](DEPLOYMENT.md#what-you-need) and
the gated [ActiveBench evaluation package](https://huggingface.co/datasets/StevenLKK/activebench-eval).
Request access with your Hugging Face account and review the data terms.
After approval, create a [read token](https://huggingface.co/settings/tokens)
with access to that dataset. Only the data installer needs it.

The commands below use Bash in the ActiveBench checkout. Start with one
random-walk flight in the static apartment. It needs no separate baseline
environment. The full package covers six scenes and takes roughly 4.1 GB
including the download cache.

## Install the reference views

```bash
export ACTIVEBENCH_SRC="$PWD"
docker/activebench.sh ensure bench
docker/activebench.sh fetch --scenes apartment_1 --weights evaluator
(
  read -rsp 'Hugging Face read token: ' HF_TOKEN
  echo
  export HF_TOKEN
  docker/activebench.sh paper install apartment_1
)
```

The subshell keeps the entered token out of subsequent commands. The
installer verifies the archives and files, including the reference cameras,
clean RGB, depth, masks and surface samples. To install all six scenes,
use `docker/activebench.sh fetch` and omit the scene argument after
`paper install`.

Use the same data and work directories throughout. Inside the image,
`/opt/activebench` is your checkout, `/data` holds the scene assets and
`/work` holds the reference data and results. The [container wrapper](../docker/README.md)
sets these paths. A direct host path substituted into the frozen plan can
change the reference identity.

## Freeze a plan

```bash
export ACTIVEBENCH_PAPER_ROOTS=/work/roots/pass-1
docker/activebench.sh paper freeze apartment_1 d0 random-public-v1
```

Freezing writes a plan and checks the episode, scene, references and scoring
recipe against the paper. No flight starts. For this apartment example,
look for `10 identities compared, 10 identical, 0 different`. A collision
file can also report `same content, cleaned metadata`. The published file
has portable paths. The original, published and content digests must match
the [recorded mapping](../scenes/cleaned_files.json).

Stop if any required identity differs. Check the image, the selected scene
archive and the mounted paths. Keep the failed plan. For another attempt
set a fresh `ACTIVEBENCH_PAPER_ROOTS`, such as `/work/roots/pass-2`.

### Select other baselines

Use [registered keys](METHODS.md#registered-methods) for `paper freeze`.
For the seven methods with compiled dependencies, prepare the relevant
images before freezing a new group. To assemble the entire baseline roster,
first arrange [MAGICIAN's manual weights](../docker/methods/magician/weights.json)
and all necessary scene data. Then run

```bash
docker/activebench.sh ensure campaign
export ACTIVEBENCH_IMAGE=activebench-campaign
docker/activebench.sh fetch --weights r3con activegs trace activegamer magician
export ACTIVEBENCH_PAPER_ROOTS=/work/roots/baselines-pass-1
docker/activebench.sh paper freeze apartment_1 d0
```

With no method arguments, the launcher selects the baseline environments
available in that image. Check the printed count. The full group has eight
flights, including the random walk. The RAUM group uses the [companion
launcher](https://github.com/StevenKuang/RAUM/blob/main/docs/INSTALL.md#campaign-comparison).

## Score and compare

Keep the same shell, image and plan directory. Run one flight at a time
on an idle GPU. These commands acquire the planned flights, reconstruct
their recorded views and print the results.

```bash
docker/activebench.sh paper fly apartment_1 d0
OFFLINE_JOBS=1 docker/activebench.sh paper score apartment_1 d0
docker/activebench.sh paper table apartment_1
```

A full comparison uses six scenes × four levels × three passes per method,
with seed 0. Repeat the freeze, flight and scoring steps for each combination
and use a new root for each pass. Save every attempt. A full flight followed
by scoring took about ten minutes on average on the paper hardware. One
method across 72 flights took about twelve hours.

- **Common offline** uses 3,000 optimization steps at 640 × 480 and the
  recorded views. The evaluator can use GT data after acquisition.
- **Native at deadline** uses the method's own map when its availability
  before the 300 s deadline can be verified. Post-flight refinement is
  reported separately.
- **Coverage** uses the reference surface and the full eligible stream.
  The three Gaussian scenes use rendered surrogate surfaces.

The paper's eight baseline rows used standard ROS sensor messages.
RAUM used local sensor file references over ROS. Both deliveries use
the same wall clock and can have different costs. Report the [delivery
path](BENCHMARK.md#how-sensor-data-travels), [input privileges](METHODS.md#registered-methods)
and hardware with any new comparison.

## Output layout

For `ACTIVEBENCH_PAPER_ROOTS=/work/roots/pass-1` with the default host
directories, look under `work/roots/pass-1/apartment_1__d0/`.

```text
campaign.json               Frozen methods, episode, code and evaluation settings
status.json                 Progress and failures for the group
cells/
  …/status.json             Outcome of a single flight
  …/launcher.log            First log to inspect if a method fails
  …/episode/                Observations, executed commands and method exports
offline/                    Common reconstructions and scores
report/results.csv          One row per planned flight, including failures
report/results.md           Human-readable summary
```

Run `activebench browse work/roots/pass-1/apartment_1__d0` to inspect that
group. Keep full-resolution recordings and method exports until scoring and
verification have finished. Short installation trials have a different budget
and cannot be promoted into paper results.

## Spread of single flights

The world advances during computation. Repeating an episode can produce
a different route even with the same seed. In the paper's apartment,
RAUM coverage ranged from 88.1 to 93.9% at D0 and 81.8 to 94.2% at D3.
The random walk covered 49 to 83% across all four levels. Compare
[pass means](../results/README.md) and report the number of valid flights.

### Reproducibility notes

The original plans used an earlier RAUM registry name and an explicit
repository path for TRACE. The release resolves the registered names and
uses the image's TRACE location. Source identifiers describe the code you
actually ran. Do not mix an old campaign directory with a new checkout.
See [the benchmark protocol](BENCHMARK.md) for the collision policy,
reference views and metric definitions.
