"""用户授权后的阶段2/3持久接续；等待第一阶段全量归档，不改变预登记门槛。

在持久tmux内运行：python -m analysis.continue_analysis --point_device cuda:0 --probability_device cuda:1
"""
import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir',type=Path,default=ROOT/'results/可解释与病理分析_20261117')
    parser.add_argument('--point_device',required=True)
    parser.add_argument('--probability_device',required=True)
    ns=parser.parse_args();out=ns.out_dir.resolve()
    logs=out/'中间产物/运行记录/后续阶段';logs.mkdir(parents=True,exist_ok=True)
    status_path=out/'说明/后续阶段运行状态.json'
    state={'授权依据':'用户明确要求“后面继续啊”；I1归档后接续I2/I3/P1/P2及P4；P5不启动',
           '当前阶段':'等待第一阶段全量归档','任务':{},'P5':'未启动','HMM':'尚未检测依赖'}
    environment=dict(os.environ,OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    def update():
        state['更新时间']=datetime.now().astimezone().isoformat()
        temp=status_path.with_suffix('.tmp.json')
        temp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n');temp.replace(status_path)
    def command(module,*args,python=None):
        return [python or sys.executable,'-m',module,'--out_dir',str(out),*args]
    def report():
        subprocess.run(command('analysis.followup_report'),cwd=ROOT,env=environment,check=True)
    def parallel(tasks):
        jobs={}
        for name,cmd in tasks:
            stream=(logs/(name+'.log')).open('a')
            process=subprocess.Popen(cmd,cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT)
            jobs[name]=(process,stream,cmd)
            state['任务'][name]={'状态':'运行中','pid':process.pid,'日志':str((logs/(name+'.log')).relative_to(out))}
        update();report()
        failures=[]
        while jobs:
            for name,(process,stream,cmd) in list(jobs.items()):
                code=process.poll()
                if code is None: continue
                stream.close()
                state['任务'][name].update(状态='完成' if code==0 else '失败',退出码=code)
                if code: failures.append((name,code))
                del jobs[name]
                update();report()
            if jobs: time.sleep(30)
        if failures: raise RuntimeError(f'后续分析任务失败，请查看对应日志：{failures}')
    def hmm_python():
        if importlib.util.find_spec('glhmm') is not None: return sys.executable
        candidate=ROOT/'.runtime_tmp/脑状态环境/bin/python'
        if candidate.exists():
            probe=subprocess.run([str(candidate),'-c','from glhmm.glhmm import glhmm'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if probe.returncode==0: return str(candidate)
        return None
    os.chdir(ROOT)
    update();report()
    try:
        while True:
            flags=[out/'中间产物/阶段一'/f'{model}_{cohort}'/'归因完成.json'
                   for model in ('P0','概率分段保真') for cohort in ('HC','MDD')]
            final_log=out/'中间产物/阶段一持久会话.log'
            archived=final_log.exists() and '第一阶段全量计算及汇总完成' in final_log.read_text()
            if all(path.exists() for path in flags) and archived: break
            # 等待的对象是已启动的持久会话；其意外退出时明确失败，避免无限假运行。
            alive=subprocess.run(['tmux','has-session','-t','neurotwin_analysis_stage1_20261117'],
                                  stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
            if not alive: raise RuntimeError('第一阶段持久会话已退出且尚未完成全量归档；应先检查阶段一日志')
            time.sleep(30)
        state['当前阶段']='第一阶段_全量归因验收';update();report()
        parallel([('第一阶段归因验收',command('analysis.attribution_acceptance'))])
        state['当前阶段']='第二阶段_跨权重特征提取';update();report()
        parallel([('跨权重特征_P0',command('analysis.mechanistic_features','--device',ns.point_device,'--models','P0')),
                  ('跨权重特征_概率',command('analysis.mechanistic_features','--device',ns.probability_device,'--models','概率分段保真'))])
        state['当前阶段']='第二阶段_机制与病理全量计算'
        hpython=hmm_python()
        state['HMM']='环境已具备，按MAR-HMM执行' if hpython else '等待用户安装授权或可用GLHMM环境；不以其他HMM替代'
        update()
        tasks=[('I2线性探针',command('analysis.clinical_probes','--part','I2')),
               ('P1常模偏离',command('analysis.normative_markers')),
               ('P2_LEiDA',command('analysis.brain_states','--method','LEiDA')),
               ('I3虚拟扰动_P0',command('analysis.virtual_perturbation','--device',ns.point_device,'--models','P0')),
               ('I3虚拟扰动_概率',command('analysis.virtual_perturbation','--device',ns.probability_device,'--models','概率分段保真'))]
        if hpython: tasks.append(('P2_MAR_HMM',command('analysis.brain_states','--method','HMM',python=hpython)))
        parallel(tasks)
        parallel([('I3响应统计与空间收敛',command('analysis.perturbation_report'))])
        # 长任务期间若依赖已由用户授权安装，自动补齐对应分支；脚本自身不安装包。
        if not hpython:
            hpython=hmm_python()
            if hpython:
                state['HMM']='已检测到授权安装后的可用环境，补齐MAR-HMM';update()
                parallel([('P2_MAR_HMM',command('analysis.brain_states','--method','HMM',python=hpython))])
        state['当前阶段']='第三阶段_独立临床预测' if hpython else '第三阶段_可用特征预测；HMM依赖项仍未完成'
        update();report()
        parallel([('P4独立临床预测',command('analysis.clinical_probes','--part','P4'))])
        state['当前阶段']='阶段2与P4全量完成；P5未启动' if hpython else '已完成可执行分支；P2的HMM及其预测分支等待依赖，不能宣称全部完成'
        update();report()
    except BaseException as error:
        state['当前阶段']='接续任务中断';state['错误']=repr(error);update();report()
        raise


if __name__=='__main__': main()
