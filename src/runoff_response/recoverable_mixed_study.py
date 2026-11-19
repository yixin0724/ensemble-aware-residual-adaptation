"""Resume complete optimization epochs without replacing the numerical kernels.

An interrupted directory is preserved before a new canonical attempt begins.
Only hash-verified complete snapshots are restored. Completed overlap epochs
must replay exactly; partial epochs are recomputed. Original job and study
wall-clock allocations remain in force across all attempts.
"""
from datetime import datetime, timezone
from pathlib import Path
import math
import shutil
import signal
import time

import numpy as np
import torch

from .io import load_npz,read_json,save_npz,sha256,source_record,timestamp,verify_records,write_json
from .prepared_mixed_study import MixedStudy,exact_state


def write_complete(path,value):
    """Expose complete JSON only; an interrupted temporary file is retained."""
    path=Path(path)
    if path.exists(): raise FileExistsError(path)
    temporary=path.with_name(path.name+f".{time.time_ns()}.pending")
    write_json(temporary,value)
    temporary.rename(path)


class OriginalJobGuard:
    def __init__(self,guard,started_utc):
        self.guard,self.started = guard,datetime.fromisoformat(started_utc)
        remaining=self.guard.budget.job_seconds-self.elapsed()
        if remaining<=0:
            raise TimeoutError("The original fitting job allocation has elapsed")
        signal.alarm(max(1,math.ceil(remaining)))

    def elapsed(self):
        return (datetime.now(timezone.utc)-self.started).total_seconds()

    def check(self):
        value=self.guard.check()
        elapsed=self.elapsed()
        if elapsed>=self.guard.budget.job_seconds:
            raise TimeoutError("The original fitting job allocation has elapsed")
        if self.guard.training_active and elapsed>=self.guard.budget.training_seconds:
            raise TimeoutError("The original fitting training allocation has elapsed")
        return dict(value,original_job_elapsed_seconds=elapsed)

    def begin_training(self):
        self.guard.begin_training();self.check()

    def end_training(self):
        self.check();self.guard.end_training()

    def close(self):
        self.guard.close()


class RecoverableMixedStudy(MixedStudy):
    def __init__(self,*args,resume=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.resume=resume
        source=source_record(Path(__file__),self.root)
        if source not in self.sources:
            raise ValueError("Bind the recovery coordinator source in the study configuration")

    def _completed_epoch(self,epoch,folder):
        """No-op boundary hook for real interruption checks on used data."""

    def _finish(self,folder,**fields):
        result=dict(created_utc=timestamp(),status="completed",configuration_sha256=self.config_sha,
            resources=self.guard.check(),**fields,
            outputs=[source_record(p,self.root) for p in sorted(folder.rglob("*")) if p.is_file()])
        write_complete(folder/"report.json",result)
        return result

    def _restore_attempt(self,folder,job):
        if not self.resume:
            raise FileExistsError("An incomplete fit requires explicit resume with its original budgets")
        initial=read_json(folder/"job.json")
        if initial["job"]!=job or initial["configuration_sha256"]!=self.config_sha:
            raise ValueError("The interrupted fitting job has another identity")
        if (datetime.now(timezone.utc)-datetime.fromisoformat(initial["started_utc"])).total_seconds()>=self.budget.job_seconds:
            raise TimeoutError("Do not reset an exhausted original fitting allocation")
        valid=[]
        invalid=[]
        for path in sorted((folder/"recovery").glob("epoch-*.json")):
            try:
                receipt=read_json(path)
                if receipt["configuration_sha256"]!=self.config_sha or receipt["job"]!=job:
                    raise ValueError("Recovery receipt has a different job identity")
                verify_records(receipt["outputs"],self.root)
                if [row["epoch"] for row in receipt["curve"]]!=list(range(receipt["epoch"]+1)):
                    raise ValueError("Recovery curve is not a complete epoch prefix")
                valid.append((receipt["epoch"],path,receipt))
            except (ValueError,KeyError,FileNotFoundError) as exc:
                invalid.append(dict(path=str(path.relative_to(self.root)),error=repr(exc)))
        if not valid:
            raise ValueError("No verified complete snapshot is available; preserve the failed attempt")
        epoch,path,receipt=max(valid,key=lambda row:row[0])
        before=[source_record(p,self.root) for p in sorted(folder.rglob("*")) if p.is_file()]
        archive=self.out/"interrupted-fits"/f"{time.time_ns()}-{folder.parent.name}-{folder.name}"
        archive.parent.mkdir(parents=True,exist_ok=True)
        old_prefix=str(folder.relative_to(self.root))+"/"
        receipt_relative=path.relative_to(folder)
        folder.rename(archive)
        after=[source_record(archive/record["path"][len(old_prefix):],self.root) for record in before]
        if [r["sha256"] for r in before]!=[r["sha256"] for r in after]:
            raise AssertionError("Preserving the interrupted fit changed its bytes")
        folder.mkdir(parents=True)
        write_complete(folder/"job.json",initial)
        # Copy only complete snapshot files. The preserved attempt retains every
        # later or partial file; none of those bytes is adopted as trained state.
        def copy_record(record):
            if not record["path"].startswith(old_prefix):
                raise ValueError("A recovery payload points outside its fitting job")
            suffix=record["path"][len(old_prefix):]
            dest=folder/suffix
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists(): shutil.copy2(archive/suffix,dest)
            current=source_record(dest,self.root)
            if current["sha256"]!=record["sha256"]:
                raise ValueError("Copied recovery payload differs")
            return current
        state=copy_record(receipt["training_state"])
        checkpoints={key:{name:copy_record(record) for name,record in item.items()}
                     for key,item in receipt["checkpoints"].items()}
        receipt=dict(receipt,training_state=state,checkpoints=checkpoints,
            outputs=[state,*[r for item in checkpoints.values() for r in item.values()]])
        write_complete(folder/"recovery"/f"epoch-{epoch:03d}.json",receipt)
        overlap={}
        for item in sorted((archive/"epoch-rows").glob("*.json")):
            row=read_json(item)
            if row["epoch"]>epoch:
                overlap[row["epoch"]]=row
        write_complete(folder/"recovery-import.json",dict(created_utc=timestamp(),original_start=initial["started_utc"],
            restored_epoch=epoch,original_paths=before,preserved_paths=after,
            original_receipt=source_record(archive/receipt_relative,self.root),invalid_receipts=invalid,
            complete_overlap_epochs=sorted(overlap),partial_epoch_adopted=False,allocation_reset=False))
        return initial,receipt,archive,overlap,old_prefix

    def _fit(self,family,recipe,seed,phase,maximum,checkpoints,folder):
        item=self.plan["families"][family]
        if recipe not in item["recipes"]:
            raise ValueError("Undeclared optimization recipe")
        job=dict(family=family,recipe=recipe,seed=seed,phase=phase,maximum=maximum,checkpoints=list(checkpoints))
        if (folder/"report.json").exists():
            if not self.resume: raise FileExistsError(folder/"report.json")
            value=self._report(folder)
            if any(value[key]!=expected for key,expected in dict(family=family,recipe=recipe,seed=seed,
                    phase=phase,completed_epochs=maximum).items()):
                raise ValueError("Existing completed fit belongs to another job")
            return value
        recovered=None;archive=None;overlap={};old_prefix=None
        if folder.exists():
            initial,recovered,archive,overlap,old_prefix=self._restore_attempt(folder,job)
        else:
            folder.mkdir(parents=True)
            initial=dict(started_utc=timestamp(),configuration_sha256=self.config_sha,job=job)
            write_complete(folder/"job.json",initial)
        self.guard=OriginalJobGuard(self.guard,initial["started_utc"])
        rates=item["recipes"][recipe]
        runtime=self._runtime(family)
        prepared=runtime.prepare(phase,family,indices=self.plan["subset_indices"].get(phase))
        validation=runtime.prepare("selection",family) if phase=="train" else prepared
        if recovered is None:
            model,optimizer,rng=runtime.initial(family,learning_rate=rates[0],seed=seed,
                weight_decay=self.plan["weight_decay"])
            start_epoch=0;curve=[];saved={}
        else:
            state=recovered["training_state"]
            model,optimizer,rng,completed,recovered_phase=runtime.restore_training_state(
                self.root/state["path"],prepared,expected_sha256=state["sha256"])
            if completed!=recovered["epoch"] or recovered_phase!=phase:
                raise ValueError("Restored state and receipt differ")
            start_epoch=completed+1;curve=list(recovered["curve"]);saved=dict(recovered["checkpoints"])
        started=time.monotonic();replay=[]
        self.guard.begin_training()
        for epoch in range(start_epoch,maximum+1):
            row=dict(epoch=epoch,learning_rate=rates[max(0,epoch-1)])
            if epoch:
                for group in optimizer.param_groups: group["lr"]=row["learning_rate"]
                begin=time.monotonic()
                row["training"]=runtime.train_epoch(model,optimizer,prepared,rng,self.guard)
                row["epoch_seconds"]=time.monotonic()-begin
            if epoch in checkpoints:
                dest=folder/f"epoch-{epoch:03d}"
                dest.mkdir()
                with (dest/"model.pt").open("xb") as stream:
                    torch.save(dict(model=model.specification(),state=model.state_dict()),stream)
                save_npz(dest/"prediction.npz",prediction=runtime.predict(model,validation))
                saved[str(epoch)]={name:source_record(dest/file,self.root)
                    for name,file in (("model","model.pt"),("prediction","prediction.npz"))}
            if epoch in overlap:
                expected=overlap[epoch]["row"]
                exact_state({k:v for k,v in row.items() if k!="epoch_seconds"},
                            {k:v for k,v in expected.items() if k!="epoch_seconds"})
                previous=overlap[epoch]["checkpoint"]
                if previous is not None:
                    for key,record in previous.items():
                        old=archive/record["path"][len(old_prefix):]
                        if sha256(old)!=record["sha256"]: raise ValueError("Preserved complete overlap changed")
                        new=self.root/saved[str(epoch)][key]["path"]
                        if key=="model":
                            exact_state(torch.load(old,weights_only=True),torch.load(new,weights_only=True))
                        else: exact_state(load_npz(old),load_npz(new))
                replay.append(dict(epoch=epoch,training_exact=True,checkpoint_exact=previous is not None))
            curve.append(row)
            if epoch%8==0 or epoch==maximum:
                state_path=folder/f"training-state-{epoch:03d}.pt"
                runtime.save_training_state(state_path,prepared,model,optimizer,rng,completed_epoch=epoch)
                state=source_record(state_path,self.root)
                write_complete(folder/"recovery"/f"epoch-{epoch:03d}.json",dict(configuration_sha256=self.config_sha,
                    job=job,epoch=epoch,curve=curve,checkpoints=saved,training_state=state,
                    outputs=[state,*[r for item in saved.values() for r in item.values()]]))
            write_complete(folder/"epoch-rows"/f"{epoch:03d}.json",
                dict(epoch=epoch,row=row,checkpoint=saved.get(str(epoch))))
            write_json(folder/"progress.json",dict(updated_utc=timestamp(),last_complete_epoch=epoch,
                seconds=time.monotonic()-started,resources=self.guard.check()),replace=True)
            if epoch%4==0 or epoch==maximum:
                self._announce("fitting",family=family,recipe=recipe,seed=seed,phase=phase,
                    epoch=epoch,maximum=maximum,resumed=recovered is not None)
            self._completed_epoch(epoch,folder)
        self.guard.end_training()
        if set(overlap)-{row["epoch"] for row in replay}:
            raise AssertionError("Not every complete overlap epoch was rechecked")
        final=saved[str(maximum)]
        restored=runtime.load_frozen(self.root/final["model"]["path"],family,expected_sha256=final["model"]["sha256"])
        np.testing.assert_array_equal(runtime.predict(restored,validation),
            load_npz(self.root/final["prediction"]["path"])["prediction"])
        state_path=folder/f"training-state-{maximum:03d}.pt"
        recovered_state=runtime.restore_training_state(state_path,prepared,expected_sha256=sha256(state_path))
        exact_state(model.state_dict(),recovered_state[0].state_dict())
        exact_state(optimizer.state_dict(),recovered_state[1].state_dict())
        exact_state(rng.bit_generator.state,recovered_state[2].bit_generator.state)
        if recovered_state[3]!=maximum: raise AssertionError("Recovery epoch differs")
        write_json(folder/"curve.json",curve)
        write_json(folder/"overlap-checks.json",replay)
        return self._finish(folder,family=family,recipe=recipe,seed=seed,phase=phase,checkpoints=saved,
            training_state=source_record(state_path,self.root),completed_epochs=maximum,
            rows=len(prepared.dataset["issue"]),
            latest_fit_maturity=str((prepared.dataset["target_date"]+np.timedelta64(2,"D")).max()),
            save_reload_and_full_state_exact=True,parameters=sum(v.numel() for v in model.parameters()),
            seconds=time.monotonic()-started,original_job_started_utc=initial["started_utc"],
            resumed_from_epoch=None if recovered is None else recovered["epoch"],
            complete_overlap_epochs_rechecked=len(replay),original_allocations_preserved=True)


def main():
    import argparse
    from threadpoolctl import threadpool_limits
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",required=True)
    parser.add_argument("--configuration",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--action",required=True,choices=("fit","select","refit","repeat-refit","seal","predict","repeat-predict","evaluate"))
    parser.add_argument("--family")
    parser.add_argument("--recipe")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--later-bundle")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    study=RecoverableMixedStudy(args.source_root,args.configuration,args.output,resume=args.resume)
    with threadpool_limits(limits=study.budget.threads):
        study.run(args.action,family=args.family,recipe=args.recipe,seed=args.seed,later_bundle=args.later_bundle)


if __name__=="__main__":
    main()
