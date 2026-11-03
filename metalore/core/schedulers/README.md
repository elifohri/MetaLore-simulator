# Radio schedulers

`resource_fair` is the original equal-share baseline.

`load_aware` keeps PPO's original class split and only divides each UE or sensor
class pool among its individual devices. The main signal is the amount of queued
data (`bits_remaining`) in each device TX queue. A small oldest-job-age term and
a fairness floor among backlogged devices protect AoRI/AoSI. Empty queues receive
zero bandwidth for that step, so bandwidth is not wasted on idle devices.

The scheduler sees current-step arrivals because job generation occurs before the
radio allocation decision inside `MetaLoreEnv.step()`.
