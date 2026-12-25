| model                          |       size |     params | backend    | threads |         lm | rpk |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | ---------: | --: | --------------: | -------------------: |
| nemotron_h_moe 31B.A3.5B Q4_0  |  16.74 GiB |    31.58 B | CPU        |       8 |       mmap |   0 |           pp512 |         29.94 ± 2.70 |
| nemotron_h_moe 31B.A3.5B Q4_0  |  16.74 GiB |    31.58 B | CPU        |       8 |       mmap |   0 |           tg128 |         13.74 ± 0.59 |

build: 830f776 (1)
