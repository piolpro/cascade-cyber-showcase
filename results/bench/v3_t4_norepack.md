| model                          |       size |     params | backend    | threads |         lm | rpk |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | ---------: | --: | --------------: | -------------------: |
| nemotron_h_moe 31B.A3.5B Q4_0  |  16.74 GiB |    31.58 B | CPU        |       4 |       mmap |   0 |           pp512 |         23.72 ± 2.01 |
| nemotron_h_moe 31B.A3.5B Q4_0  |  16.74 GiB |    31.58 B | CPU        |       4 |       mmap |   0 |           tg128 |          7.03 ± 0.62 |

build: 830f776 (1)
