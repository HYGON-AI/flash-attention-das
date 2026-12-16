### 内部人员（仓库维护者）

1. 提交 PR 后，在右侧 **Labels** 中手动添加 `run-hygon-ci`，启动 wheel 编译和 HCU 测试。
2. 如果页面显示 **Update branch**，先更新 PR 分支，再为新提交添加 `run-hygon-ci`。如果旧标签还在，先移除再添加。
3. 本次PR的提交人员需要负责跟进 本次 CI 的所有流程和评审，及时处理失败或评审意见，直到这笔 PR 合入 `main`。

### 外部贡献者

1. 从个人 fork 提交 PR 后，请在 PR 里留言联系内部人员或仓库维护者，由有写权限的人添加 `run-hygon-ci`，启动 wheel 编译和 HCU 测试。
2. 如果页面显示 **Update branch**，先更新自己的 PR 分支，再联系维护者为新提交重新添加标签。更新前的 CI 结果对应旧提交。
3. 在 **Checks** 中跟进结果，并处理评审意见。Quality Gate、wheel 编译和 HCU 测试都通过且评审批准后，由维护者合入 `main`。
