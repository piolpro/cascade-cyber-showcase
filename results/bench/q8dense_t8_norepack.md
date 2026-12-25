| model                          |       size |     params | backend    | threads |         lm | rpk |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | ---------: | --: | --------------: | -------------------: |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.59 GiB |    31.58 B | CPU        |       8 |       mmap |   0 |           pp512 |         26.70 ± 6.77 |
| nemotron_h_moe 31B.A3.5B Q4_0  |  17.59 GiB |    31.58 B | CPU        |       8 |       mmap |   0 |           tg128 |          7.25 ± 1.81 |

build: 830f776 (1)
