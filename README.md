# Water sensor network analytics

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

Three connected tools for the analytical layer of a water quality sensor
network:

1. **Placement.** Where should a limited number of sensors go?
2. **Fault versus event.** When a sensor reading looks wrong, is the
   instrument failing or is the water changing?
3. **Maintenance scheduling.** With finite crew hours, which sensors should be
   serviced first?

Each is a small, tested Python module with a command line entry point. Every
number below is reproduced by `python experiments/run_all.py`.

## 1. Sensor placement under a budget

`sensornet.placement` simulates contamination scenarios in a water
distribution network with EPANET (through [WNTR](https://github.com/USEPA/WNTR)),
records what each candidate location would see and when, and picks the
locations that minimize the average damage done before the first sensor
responds. The selection is solved exactly as a mixed-integer program (a
p-median model with a knapsack budget, HiGHS via SciPy) and compared with a
greedy heuristic and with random placement. Sensors can have unequal
installation costs.

**Study:** EPANET example network Net3 (92 junctions), 184 scenarios (a
12-hour injection at every junction, starting at hour 0 and hour 12),
detection threshold 0.1 mg/L, 48-hour horizon.

![Placement results](docs/figures/placement.png)

| Sensors | Detection time, optimal (h) | Greedy (h) | Random (h) | Detected, optimal | Detected, random |
|---|---|---|---|---|---|
| 1 | 17.4 | 17.4 | 32.7 | 74% | 37% |
| 3 | 8.8 | 9.6 | 22.4 | 87% | 59% |
| 5 | 6.4 | 6.6 | 18.3 | 92% | 67% |
| 8 | 4.3 | 4.5 | 14.8 | 97% | 74% |
| 12 | 2.3 | 2.3 | 12.0 | 100% | 79% |

Five well-placed sensors detect contamination in about half the time that
twelve randomly placed sensors do (6.4 hours against 12.0). Every solution was
proven optimal by the solver in under two seconds. The greedy heuristic stays
within 14 percent of optimal at every budget, which matters for networks too
large to solve exactly.

The same model also reports each sensor's **criticality**: how much
performance is lost if that one sensor goes out of service. In the
five-sensor network, losing the most critical sensor adds 5.5 hours to the
mean detection time; losing the least critical adds 0.8 hours. That number
feeds the scheduler below.

```bash
sensornet place --network Net3 --budget 5 --objective time
```

## 2. Instrument fault or water-quality event?

A threshold alarm cannot tell a fouled probe from a contaminant slug. Both
push a reading out of range, and both page an operator.
`sensornet.classify` looks at all channels of a multi-parameter sonde
together over a 24-hour window and assigns one of three labels: normal,
instrument fault, water-quality event.

**Data:** 45 days of 15-minute readings (temperature, specific conductance,
dissolved oxygen, pH, turbidity) from ten U.S. Geological Survey stream
stations in Texas, 5 November to 20 December 2026. USGS data in this window
are provisional.

**Labels:** Public sensor archives do not say which excursions were faults.
Labelled examples were made the way the event-detection literature makes
them: real records with disturbances of known type superimposed
([`inject.py`](src/sensornet/inject.py)). Faults are spikes, stuck values,
drift, offsets and logger glitches. Events are two to four channels
responding together with a rise, a plateau and a recovery. Magnitudes are 3
to 12 times each channel's own variability.

**Evaluation:** 4,500 windows. The model is always scored on stations it was
not trained on.

![Fault versus event](docs/figures/fault_vs_event.png)

| Share of windows raised to an operator as an event | Threshold alarm | Classifier |
|---|---|---|
| Normal windows | 54% | 11% |
| Instrument faults | 72% | 14% |
| Water-quality events | 92% | 83% |

The classifier cuts false event alarms about fivefold, both from instrument
faults and from ordinary conditions, and gives up nine points of event
detection to do it.

What it does not do well, stated plainly:

- **Overall three-way accuracy is 72%.** Most of the error is between
  "normal" and "fault", not around events.
- **Stuck sensors are recognized 30% of the time and drift 43%.** A sensor
  that freezes while the river is steady looks exactly like a steady river.
  These need a different test (comparison with a neighbouring station or a
  redundant probe).
- **Small events are missed more often:** 63% recall at 3 to 4 times
  background variability, 93% at 8 to 10 times.
- **"Normal" windows are not clean.** They are real data and contain real
  storms and real instrument problems that nobody labelled. Some of the 11%
  "false" alarms are the classifier correctly noticing a storm.
- **The events are simulated.** Performance on real contamination incidents
  is unknown and would have to be established with a utility's own incident
  records.

```bash
sensornet classify --days 45
```

## 3. Maintenance scheduling

`sensornet.schedule` takes each sensor's probability of being faulty, its
criticality and its service time, and assigns visits to days so that the
expected risk removed is as large as the crew hours allow. It is solved
exactly as an integer program and compared with the usual practice of
visiting whichever sensors look most broken.

**Study:** the twelve-sensor Net3 network, one crew, 8 hours a day, 3 days.
Criticality comes from the placement model. The fault probabilities in this
example are fixed illustrative values, since Net3 is a simulated network with
no sensor history.

| Plan | Expected risk removed | Sensors visited |
|---|---|---|
| Optimized | 44.1% | 4 |
| Ranked by fault probability times criticality | 43.9% | 3 |
| Ranked by fault probability alone | 25.4% | 5 |

Ranking by fault probability alone visits more sensors and removes far less
risk, because it spends the week on sensors whose loss barely matters. Almost
all of the gain comes from weighting by criticality; the optimizer adds a
little on top by packing the days better.

```bash
sensornet schedule sensors.csv --crews 2 --hours 8 --days 5
```

`sensors.csv` needs the columns `sensor, p_fault, criticality, service_hours`.

## How the pieces connect

```
placement ──► sensor locations ──► criticality of each sensor ──┐
                                                                ├──► schedule
sensor readings ──► classifier ──► probability each is faulty ──┘
```

The placement study uses a distribution network and the classifier study uses
river sondes because those are the best open datasets for each problem. No
public dataset has both a pipe network and its sensor history. Running all
three on one utility's own network is the intended next step.

## Install and reproduce

```bash
pip install -e ".[dev]"
pytest                               # 29 tests, offline
python experiments/run_all.py        # all studies; downloads USGS data on first run
```

## Related work

The placement formulation follows Berry et al. (2006), "Sensor placement in
municipal water networks with temporal integer programming models", *Journal
of Water Resources Planning and Management*, and the Battle of the Water
Sensor Networks (Ostfeld et al., 2008). Sandia's
[Chama](https://github.com/sandialabs/chama) is a fuller implementation of
impact-based placement. Multi-parameter event detection in drinking water
was established by EPA's CANARY software.

This project implements the analysis layer of the architecture described in:

> Rahaman, T. (2025). Smart Environmental Monitoring Systems for Air and Water
> Quality Management. *American Journal of Advanced Technology and Engineering
> Solutions*, 1(01), 1–19.

## Data sources

- EPANET example networks, distributed with WNTR (U.S. EPA; public domain).
- U.S. Geological Survey, National Water Information System, Instantaneous
  Values Service. <https://waterservices.usgs.gov/>

This project is not affiliated with or endorsed by EPA or USGS.

## More

- [Methods note](docs/METHODS.md)
- [Runnable example](examples/quickstart.py)
- [Changelog](CHANGELOG.md)

## License

MIT. See [LICENSE](LICENSE).
