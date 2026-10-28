# Translation, Meaning, and Engineering Illustration

| Chinese | Pinyin | English | Interpretation and boundary |
|---|---|---|---|
| 工作记忆 | gōngzuò jìyì | Working memory | In our coordinator: active task state. Not a universal synonym for a context window or a claim about human cognition. |
| 会话状态 | huìhuà zhuàngtài | Session state | Context and progress of one interaction. The movie does not test restart restoration. |
| 团队记忆 | tuánduì jìyì | Team memory | Shared knowledge or memory assets. Sharing information is not the same as granting exclusive authority. |
| 记忆片段 | jìyì piànduàn | Memory fragments | Retained pieces of information. A delayed snapshot is an analogy, not a retrieval-system benchmark. |
| 观测时效 | guāncè shíxiào | Observation freshness | Age and present usefulness of evidence. This is our operational label, not a universal vendor memory category. |
| 长期记忆 | chángqī jìyì | Long-term memory | Information retained for later use. A static map illustrates a role, not learned cross-session memory. |

## Primary Engineering Sources

- [Tencent Hy-Memory 2.0](https://memory.hunyuan.tencent.com/): distinguishes
  chat, working and coding memory. Its working-memory description includes
  task progress and the conditions under which retained experience applies.
- [Alibaba AgentRun memory storage](https://help.aliyun.com/zh/agentrun/memory-storage-overview):
  memory, conversation history and session state.
- [Tencent Agent Memory](https://cloud.tencent.cn/document/product/1813/132100):
  short-term context, longer-term knowledge and team assets.
- [Alibaba Bailian long-term memory](https://help.aliyun.com/zh/model-studio/long-term-memory):
  retained fragments and structured variables for later retrieval.

Sources were consulted on October 27-28, 2026. They motivate terminology, not
proofs about our controller. We have not integrated or benchmarked their products.

## Additional Vocabulary for Future Lessons

| Chinese | English | Candidate illustration |
|---|---|---|
| 长程智能体 | Long-horizon agent | Persistent identity across a multistep task |
| 端到端交付 | End-to-end delivery | Verified completion, not just command submission |
| 自主纠错 | Autonomous self-correction | Reconcile unresolved actions before retrying |
| 算力流向 | Compute-resource allocation | Where capacity is allocated across workloads |
| 算力调度 | Compute scheduling | How pending work receives execution time |
| 安全边界 | Safety boundary / security perimeter | Distinguish physical constraints from software permissions |

These are proposed lesson connections, not claims that the current simulator
implements model self-training, cloud virtualization, MoE routing or GUI agents.
