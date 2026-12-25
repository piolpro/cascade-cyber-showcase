| model                          |       size |     params | backend    | threads |         lm | rpk |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | ---------: | --: | --------------: | -------------------: |
| nemotron_h_moe 31B.A3.5B IQ4_NL - 4.5 bpw |  17.59 GiB |    31.58 B | CPU        |       8 |       mmap |   0 |           pp512 |         30.61 ± 1.80 |
| nemotron_h_moe 31B.A3.5B IQ4_NL - 4.5 bpw |  17.59 GiB |    31.58 B | CPU        |       8 |       mmap |   0 |           tg128 |          8.99 ± 0.56 |

build: 830f776 (1)
