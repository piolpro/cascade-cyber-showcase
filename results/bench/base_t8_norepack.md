| model                          |       size |     params | backend    | threads |         lm | rpk |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | ---------: | --: | --------------: | -------------------: |
| nemotron_h_moe 31B.A3.5B Q4_0  |  16.81 GiB |    31.58 B | CPU        |       8 |       mmap |   0 |           pp512 |         26.75 ± 0.72 |
| nemotron_h_moe 31B.A3.5B Q4_0  |  16.81 GiB |    31.58 B | CPU        |       8 |       mmap |   0 |           tg128 |         12.45 ± 2.98 |

build: 830f776 (1)
