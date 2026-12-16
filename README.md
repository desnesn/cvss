# CVSS classification

This repo tracks my work on CVSS classification

## AIxDKE

The AIxDKE folder contains the code and results developed for the paper published at the AIxDKE 2027 conference https://www.aixdke.org/

Due to the size over 100M, to recriate the original all_cves_2026-10-14.data use the following command:

```
$ pushd AIxDKE/data/2026-10-14/
$ dd if=all_cves_2026-10-14.data.part1 of=all_cves_2026-10-14.data bs=1M
$ dd if=all_cves_2026-10-14.data.part2 of=all_cves_2026-10-14.data bs=1M oflag=append conv=notrunc
$ popd
```
