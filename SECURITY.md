# 安全说明

只维护 `main` 分支的最新版本。

## 报告漏洞

请不要发公开的 issue。请到本仓库的 [Security 页](https://github.com/wupujun/songmaker/security)点 “Report a vulnerability”，内容只有维护者能看到。这是个人项目，会尽快回复，但不保证时间。

*Please report vulnerabilities privately through the repository's Security tab, not in public issues.*

## 使用时要知道的

- 界面没有登录功能，默认只在本机（`127.0.0.1`）打开。不要改成对外的地址，也不要直接放到公网上。
- DeepSeek 密钥以明文存在本机的 `data/settings/`，文件只有你自己的系统用户能读。
- 模型文件请只从 [THIRD_PARTY.md](THIRD_PARTY.md) 写的原处下载。本仓库直接载入的 PyTorch 模型都用 `weights_only=True`，不运行文件里夹带的代码；上游程序（ACE-Step、Seed-VC、Demucs 等）怎样载入模型由它们自己决定。
