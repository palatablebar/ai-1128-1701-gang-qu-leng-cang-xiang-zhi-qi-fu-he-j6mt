# 模拟业务单据

`reefer_tickets.csv` 保存港区冷藏箱滞期复核的历史和当前单。`release_clock_receipts.csv` 保存历史回执，当前单刻意没有真值。

样例含重复传输、同修订冲突、空读数、未来补录、迟到回执和新分类。`phase` 确定分区，`locked` 和 `clearance` 是受理状态。退回原因可由 `/api/inbox` 或 `inbox` 命令复查。

错单演示票 `1701-0701` 两版回执实绩一致、堆场读数被实测更正，读数影响大于更正后残差，分流为退回单据源；`1701-0702` 两版回执实绩不同，按关卡留待核。其余多修订票只收到原版回执（或为无回执的当前单），同样留待核。完整去向与依据见 `/api/error-triage` 或 `python -m berthclock.cli triage`。
