| model                          |       size |     params | backend    | threads |         lm | rpk |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | ---------: | --: | --------------: | -------------------: |
| nemotron_h_moe 31B.A3.5B F16   |  18.80 GiB |    31.58 B | CPU        |       8 |       mmap |   0 |           pp512 |         30.92 ± 1.27 |
| nemotron_h_moe 31B.A3.5B F16   |  18.80 GiB |    31.58 B | CPU        |       8 |       mmap |   0 |           tg128 |          4.89 ± 0.18 |

build: 830f776 (1)
