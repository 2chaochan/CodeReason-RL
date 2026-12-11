"""Archive CPU-only structural evidence; never loads the 4B model or starts jobs."""
import argparse
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from grpo.common import digest,fingerprint,read_json,write_json,source_hashes
from grpo.kodcode_state import frozen_eval_ids,readlines
from grpo.public_example_protocol import DEFAULT,load_contract


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',type=Path,required=True);p.add_argument('--tests-log',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'reports/experiments/kodcode-grpo-structural-v1');a=p.parse_args()
    smoke=read_json(a.smoke/'report.json');assert smoke['passed'] and smoke['source_hashes']==source_hashes()
    tests=a.tests_log.read_text(encoding='utf8',errors='replace');n=int(re.search(r'Ran (\d+) tests',tests).group(1))
    assert n==10 and tests.rstrip().endswith('OK')
    judge=read_json(a.output/'judge-acceptance.json');assert judge['passed'] and judge['code']==source_hashes()
    protocol,tasks,_,baseline=load_contract();ids=frozen_eval_ids(tasks,'pilot237');base={r['task_id']:r for r in baseline}
    points=readlines(a.smoke/'three-step/steps.jsonl')
    assert len(points)==3 and [r['effective_groups'] for r in points]==[6,0,6]
    one=read_json(a.smoke/'three-step/batches/000001/samples.json')
    three=read_json(a.smoke/'three-step/batches/000003/samples.json')
    assert one['identity']['policy_hash']!=three['identity']['policy_hash']
    a.output.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(a.smoke/'report.json',a.output/'cpu-smoke.json')
    shutil.copyfile(a.smoke/'three-step/steps.jsonl',a.output/'cpu-three-step-metrics.jsonl')
    write_json(a.output/'unit-tests.json',{'passed':True,'tests':n,'log_sha256':digest(a.tests_log),
               'test_file_sha256':digest(ROOT/'tests/test_kodcode_training.py'),
               'coverage':['independent group advantages','invalid groups do not dilute loss','completion-only token alignment','stop-string padding excluded from training actions',
                 'fixed evaluation selection/config','evaluation cache outage and tamper rejection',
                 '25-batch save/evaluation failure recovery','incomplete sampling fails closed','training judge outage reuses same cached rollout']})
    write_json(a.output/'evaluation-selection.json',{'mode':'pilot237','seed':42,'validation87':[t for t in ids if t.startswith('mbpp_validation_')],
               'mbpp_train150':[t for t in ids if t.startswith('mbpp_train_')],
               'scope':'Fixed MBPP development subset; never KodCode gradient data; exploratory, not461 primary',
               'existing_sft_pass1_32':sum(float(base[t]['hidden_pass_at_1_32']) for t in ids)/len(ids),
               'protocol_sha256':digest(DEFAULT/'protocol.json')})
    lengths=read_json(a.output/'prompt-lengths.json');assert all(n==0 for n in lengths['over2048'].values())
    files=['cpu-smoke.json','cpu-three-step-metrics.jsonl','unit-tests.json','judge-acceptance.json','evaluation-selection.json','prompt-lengths.json']
    summary={'passed':True,'gpu_used':False,'four_b_model_loaded':False,'four_b_training_started':False,
             'cpu_three_batch_smoke':{'effective_groups':[6,0,6],'updated':[True,False,True],'actual_optimizer_steps':2,
                 'adam_unchanged_on_skipped_step':True,'effective16_equals8_accum2':True,'resume_exact':True},
             'tests':n,'judge_cases':len(judge['cases']),'reference_policy_checks':4000,
             'checkpoint_eval_cadence':25,'default_prompts':16,'candidates_per_prompt':8,'max_exposures':2,
             'evaluation_modes':['full461','pilot237'],'configs':{name:digest(ROOT/'grpo/configs'/name) for name in ('kodcode16.json','kodcode8-accum2.json')},
             'frozen_protocol_sha256':digest(DEFAULT/'protocol.json'),
             'pool_manifest_sha256':digest(ROOT/'data/processed/KodCode-RL-Pool-v1/manifest.json'),
             'evidence':{name:digest(a.output/name) for name in files},'implementation_sha256':source_hashes()}
    write_json(a.output/'verification.json',summary)
    text='''# KodCode GRPO 结构验证 v1

本步骤只修改训练代码，做CPU微型模型、单元测试和真实SandboxFusion判题验证；没有加载4B模型或启动GPU训练。

| CPU smoke批次 | 有效题组 / 总题组 | 参数更新 | 累计optimizer更新 |
|---|---:|---|---:|
| 1 | 6 / 16 | 是 | 1 |
| 2 | 0 / 16 | 否，Adam状态也不变 | 1 |
| 3 | 6 / 16 | 是 | 2 |

每题8候选，三批共384候选。使用随机tiny Qwen3、实际PEFT LoRA、AdamW、受控Binary奖励；新一轮使用已更新策略重新采样。
8题×累积2次与16题×1次的参数结果完全一致；14个题组的非整批尾部按4/4/4/2处理；中断恢复的参数、Adam状态和曝光游标与不中断结果完全一致。

10项单元检查通过，涵盖组内独立advantage、有效组分母、completion-only对齐、停止符后EOS填充不进入loss、评测参数冻结、第25批保存和评测故障恢复、采样预留失败不自动重抽、训练/评测断线缓存和结果篡改拒绝。

真实SandboxFusion的7个正负例检查通过：公开示例故意错误也不影响隐藏全对得1；部分隐藏通过/错解/打印PASS/伪造报告退出/跳过pytest/语法错误均得0；基础设施故障抛错、不赋0。
4000条参考解通过新增代码策略的静态兼容检查；隐藏测试本身的完整参考解正证据继承已冻结的上一阶段，不重复宣称本轮重跑4000题。
开发集Judge已与冻结SFT基线逐项核对，仅允许SSH端口不同。

实际旧SFT tokenizer的CPU检查：KodCode4000最大990 tokens、MBPP461最大294 tokens，无题超过2048，未截断。
固定试跑评测ID见evaluation-selection.json：validation87 + MBPP train150，seed42。基线直接复用既有32候选结果；正式full461评测另走冻结的配对bootstrap主指标。

入口、配置、日志、恢复与未来云端命令见[训练说明](../../../grpo/KODCODE_TRAINING.md)。训练记录每批奖励、有效组数、平均长度、token熵和真实optimizer步数；每25个batch_step保存、评测，另有最终保存。

CPU smoke的GRPO loss接近0时仍可能有非零梯度；参数/Adam变化和后续隐藏测试通过率才是这里应检查的行为证据。
这些结果不证明4B模型收益，也未验证GPU显存或吞吐。未选择最终测试集成绩来挑配方。
'''
    (a.output/'README.md').write_text(text,encoding='utf8',newline='\n')
    print('CPU structural evidence archived:',a.output)


if __name__=='__main__':main()
