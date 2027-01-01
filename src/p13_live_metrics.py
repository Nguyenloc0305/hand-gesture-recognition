"""P13 OLD-vs-NEW live metrics, paired analysis, plots and reporting."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support

from .utils import CLASS_NAMES


STATES=(*CLASS_NAMES,"Unknown","No hand")


def _classification(truth,predicted):
    macro=precision_recall_fscore_support(truth,predicted,labels=list(CLASS_NAMES),average="macro",zero_division=0)
    weighted=precision_recall_fscore_support(truth,predicted,labels=list(CLASS_NAMES),average="weighted",zero_division=0)
    return float(accuracy_score(truth,predicted)),float(macro[0]),float(macro[1]),float(macro[2]),float(weighted[2])


def per_class(frame:pd.DataFrame,system:str)->pd.DataFrame:
    truth=frame.ground_truth.astype(str).to_numpy();final=frame[f"{system}_final_pred"].astype(str).to_numpy();detected=frame.hand_detected.astype(bool).to_numpy();raw=frame[f"{system}_raw_pred"].astype(str).to_numpy()
    precision,_,f1,_=precision_recall_fscore_support(truth,final,labels=list(CLASS_NAMES),zero_division=0);rows=[]
    for index,name in enumerate(CLASS_NAMES):
        all_mask=truth==name;detected_mask=all_mask&detected;support=int(all_mask.sum());detected_support=int(detected_mask.sum())
        rows.append({"system":system.upper()+"_15","class":name,"support":support,"detected_support":detected_support,
                     "raw_correct":int(np.sum(detected_mask&(raw==name))),"raw_recall":float(np.mean(raw[detected_mask]==name)) if detected_support else 0.0,
                     "final_correct":int(np.sum(all_mask&(final==name))),"final_recall":float(np.mean(final[all_mask]==name)) if support else 0.0,
                     "precision":float(precision[index]),"f1":float(f1[index]),"unknown_count":int(np.sum(all_mask&(final=="Unknown"))),
                     "no_hand_count":int(np.sum(all_mask&(final=="No hand"))),"avg_confidence":float(frame.loc[all_mask,f"{system}_final_confidence"].mean()) if support else 0.0})
    return pd.DataFrame(rows)


def system_metrics(frame:pd.DataFrame,system:str,classes:pd.DataFrame)->dict[str,float|int]:
    truth=frame.ground_truth.astype(str).to_numpy();final=frame[f"{system}_final_pred"].astype(str).to_numpy();detected=frame.hand_detected.astype(bool).to_numpy();raw=frame[f"{system}_raw_pred"].astype(str).to_numpy()
    accuracy,mp,mr,mf,wf=_classification(truth,final)
    if detected.any():raw_acc,_,_,raw_f1,_=_classification(truth[detected],raw[detected]);det_acc,_,_,det_f1,_=_classification(truth[detected],final[detected])
    else:raw_acc=raw_f1=det_acc=det_f1=0.0
    recalls=classes.set_index("class").final_recall
    timing=frame[f"{system}_inference_ms"].to_numpy(float)
    return {"total_frames":len(frame),"accuracy":accuracy,"macro_precision":mp,"macro_recall":mr,"macro_f1":mf,"weighted_f1":wf,
            "unknown_rate":float(np.mean(final=="Unknown")),"no_hand_rate":float(np.mean(final=="No hand")),
            "valid_prediction_rate":float(np.mean(np.isin(final,CLASS_NAMES))),"avg_confidence":float(frame[f"{system}_final_confidence"].mean()),
            "avg_inference_ms":float(timing.mean()),"median_inference_ms":float(np.median(timing)),"p95_inference_ms":float(np.percentile(timing,95)),
            "detected_frames":int(detected.sum()),"detected_raw_accuracy":raw_acc,"detected_raw_macro_f1":raw_f1,
            "detected_final_accuracy":det_acc,"detected_final_macro_f1":det_f1,
            "priority_recall_mean":float(recalls.reindex(["C","Five","Point","V"]).mean()),
            "hard3_recall_mean":float(recalls.reindex(["C","Five","Point"]).mean())}


def enhanced_matrix(frame,system):
    matrix=np.zeros((6,8),dtype=int);ti={name:i for i,name in enumerate(CLASS_NAMES)};pi={name:i for i,name in enumerate(STATES)}
    for truth,pred in frame[["ground_truth",f"{system}_final_pred"]].itertuples(index=False):
        if truth in ti and pred in pi:matrix[ti[truth],pi[pred]]+=1
    return matrix


def save_matrix(matrix,xlabels,title,path):
    fig,axis=plt.subplots(figsize=(10 if len(xlabels)==8 else 7,6));image=axis.imshow(matrix,cmap="Blues",aspect="auto");fig.colorbar(image,ax=axis)
    axis.set_xticks(range(len(xlabels)),xlabels,rotation=30,ha="right");axis.set_yticks(range(6),CLASS_NAMES);axis.set_xlabel("Prediction");axis.set_ylabel("Ground truth");axis.set_title(title)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):axis.text(j,i,str(matrix[i,j]),ha="center",va="center")
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def paired(frame):
    old=frame.old_correct.astype(bool);new=frame.new_correct.astype(bool);detected=frame.hand_detected.astype(bool)
    def counts(mask):
        o=old[mask];n=new[mask];both=int((o&n).sum());old_only=int((o&~n).sum());new_only=int((~o&n).sum())
        return both,old_only,new_only,int(len(o)-both-old_only-new_only)
    all_counts=counts(np.ones(len(frame),dtype=bool));det_counts=counts(detected.to_numpy())
    return {"all_frames":len(frame),"both_correct":all_counts[0],"old_only_correct":all_counts[1],"new_only_correct":all_counts[2],"both_wrong":all_counts[3],
            "net_new_improvement":all_counts[2]-all_counts[1],"detected_frames":int(detected.sum()),"detected_both_correct":det_counts[0],
            "detected_old_only_correct":det_counts[1],"detected_new_only_correct":det_counts[2],"detected_both_wrong":det_counts[3],
            "detected_net_new_improvement":det_counts[2]-det_counts[1]}


def class_paired(frame):
    rows=[]
    for name in CLASS_NAMES:
        subset=frame[frame.ground_truth.eq(name)];old=subset.old_correct.astype(bool);new=subset.new_correct.astype(bool)
        both=int((old&new).sum());old_only=int((old&~new).sum());new_only=int((~old&new).sum())
        rows.append({"class":name,"support":len(subset),"both_correct":both,"old_only_correct":old_only,"new_only_correct":new_only,
                     "both_wrong":len(subset)-both-old_only-new_only,"net_new_improvement":new_only-old_only})
    return pd.DataFrame(rows)


def confidence_analysis(frame):
    detected=frame[frame.hand_detected.astype(bool)];result={}
    for system in ("old","new"):
        correct=detected[f"{system}_raw_correct"].astype(bool);confidence=detected[f"{system}_raw_confidence"].astype(float)
        result[system]={"correct_mean":float(confidence[correct].mean()) if correct.any() else 0.0,
                        "incorrect_mean":float(confidence[~correct].mean()) if (~correct).any() else 0.0}
    return result


def timing(frame):
    keys=("mediapipe_ms","roi_cnn_ms","old_feature_ms","new_feature_ms","old_fusion_ms","new_fusion_ms","combined_loop_ms")
    return {key:float(frame[key].mean()) for key in keys}


def verdict(old,new,old_classes,new_classes):
    raw_delta=new["detected_raw_macro_f1"]-old["detected_raw_macro_f1"];final_delta=new["macro_f1"]-old["macro_f1"]
    hard_delta=new["hard3_recall_mean"]-old["hard3_recall_mean"]
    old_rec=old_classes.set_index("class").final_recall;new_rec=new_classes.set_index("class").final_recall
    protected=min(float(new_rec[name]-old_rec[name]) for name in ("A","B","V"))
    if (raw_delta>1e-9 or final_delta>1e-9) and hard_delta>1e-9 and protected>=-.05:
        return "BETTER","NEW_15 LIVE IMPROVEMENT OBSERVED: classifier/final metrics and hard3 recall improved without >0.05 A/B/V recall regression."
    if abs(raw_delta)<=1e-9 and abs(final_delta)<=1e-9 and abs(hard_delta)<=1e-9:
        return "EQUIVALENT","NEW_15 DID NOT SOLVE LIVE DOMAIN SHIFT: OLD and NEW are equivalent on the primary live metrics."
    return "WORSE","NEW_15 DID NOT SOLVE LIVE DOMAIN SHIFT: the predefined live-improvement criteria were not met."


def write_report(output,config,completed,old,new,delta,old_classes,new_classes,pair,class_pair,times,confidence,status,reason):
    lines=["="*40,"P13 OLD 15 VS NEW 15 LIVE TEST","="*40,"","Purpose:","Determine whether optimized V2 geometric features improve real webcam recognition.","",
           "Training: NO","Test split used: NO","Ground truth: YES","Same frames: YES","Shared MediaPipe: YES","Shared ROI: YES","Shared P8 CNN logits: YES",f"Session completed: {'YES' if completed else 'NO'}","",
           "-"*40,"SESSION","-"*40,"",f"Classes: {', '.join(config['class_order'])}",f"Prepare: {config['prepare_seconds']} sec",f"Test: {config['test_seconds']} sec",f"Frames: {old['total_frames']}",""]
    for title,values,checkpoint in (("OLD 15",old,"models/p10/best_feature_fusion_model.pth"),("NEW 15",new,"models/p12/best_feature_fusion_v2_model.pth")):
        lines += ["-"*40,title,"-"*40,"",f"Checkpoint: {checkpoint}",f"Accuracy: {values['accuracy']:.6f}",f"Macro F1: {values['macro_f1']:.6f}",
                  f"Unknown Rate: {values['unknown_rate']:.6f}",f"Valid Prediction Rate: {values['valid_prediction_rate']:.6f}",
                  f"Detected Raw Accuracy: {values['detected_raw_accuracy']:.6f}",f"Detected Raw Macro F1: {values['detected_raw_macro_f1']:.6f}",
                  f"Detected Final Accuracy: {values['detected_final_accuracy']:.6f}",f"Detected Final Macro F1: {values['detected_final_macro_f1']:.6f}",
                  f"Priority Recall Mean: {values['priority_recall_mean']:.6f}",f"Hard3 Recall Mean: {values['hard3_recall_mean']:.6f}",""]
    lines += ["-"*40,"DELTA NEW - OLD","-"*40,""]+[f"{key}: {delta[key]:+.6f}" for key in ("accuracy","macro_f1","unknown_rate","valid_prediction_rate","detected_raw_accuracy","detected_raw_macro_f1","detected_final_accuracy","detected_final_macro_f1","priority_recall_mean","hard3_recall_mean")]
    for metric,title in (("final_recall","PER CLASS FINAL RECALL"),("raw_recall","PER CLASS RAW RECALL")):
        lines += ["","-"*40,title,"-"*40,""]
        for name in CLASS_NAMES:
            o=float(old_classes.loc[old_classes["class"].eq(name),metric].iloc[0]);n=float(new_classes.loc[new_classes["class"].eq(name),metric].iloc[0]);lines.append(f"{name}: OLD {o:.6f}; NEW {n:.6f}; DELTA {n-o:+.6f}")
    lines += ["","-"*40,"PAIRED ANALYSIS","-"*40,"",f"Both correct: {pair['both_correct']}",f"OLD only correct: {pair['old_only_correct']}",f"NEW only correct: {pair['new_only_correct']}",f"Both wrong: {pair['both_wrong']}",f"Net NEW improvement: {pair['net_new_improvement']}",
              "","-"*40,"DETECTED-ONLY PAIRED","-"*40,"",f"Both correct: {pair['detected_both_correct']}",f"OLD only correct: {pair['detected_old_only_correct']}",f"NEW only correct: {pair['detected_new_only_correct']}",f"Both wrong: {pair['detected_both_wrong']}",f"Net NEW improvement: {pair['detected_net_new_improvement']}",
              "","-"*40,"PER CLASS PAIRED","-"*40,""]
    for _,row in class_pair.iterrows():
        lines.append(f"{row['class']}: OLD-only {int(row['old_only_correct'])}; NEW-only {int(row['new_only_correct'])}; net {int(row['net_new_improvement']):+d}")
    lines += ["","-"*40,"INFERENCE COST","-"*40,"",f"MediaPipe: {times['mediapipe_ms']:.3f} ms",f"ROI CNN: {times['roi_cnn_ms']:.3f} ms",f"OLD geometry: {times['old_feature_ms']:.3f} ms",f"NEW geometry: {times['new_feature_ms']:.3f} ms",f"OLD fusion: {times['old_fusion_ms']:.3f} ms",f"NEW fusion: {times['new_fusion_ms']:.3f} ms",f"Combined loop: {times['combined_loop_ms']:.3f} ms",
              f"OLD detected confidence: correct {confidence['old']['correct_mean']:.6f}; incorrect {confidence['old']['incorrect_mean']:.6f}",f"NEW detected confidence: correct {confidence['new']['correct_mean']:.6f}; incorrect {confidence['new']['incorrect_mean']:.6f}",
              "","-"*40,"INTERPRETATION","-"*40,"",f"Verdict: NEW_15 {status}",reason]
    old_lookup=old_classes.set_index("class");new_lookup=new_classes.set_index("class")
    for name in ("C","Five","Point","V"):lines.append(f"{name}: final recall delta {new_lookup.loc[name,'final_recall']-old_lookup.loc[name,'final_recall']:+.6f}; raw delta {new_lookup.loc[name,'raw_recall']-old_lookup.loc[name,'raw_recall']:+.6f}.")
    gating_delta=(new["macro_f1"]-old["macro_f1"])-(new["detected_raw_macro_f1"]-old["detected_raw_macro_f1"])
    lines += [f"RAW vs gating: residual final-vs-raw Macro-F1 delta {gating_delta:+.6f}.",f"Incremental NEW-vs-OLD geometry+fusion cost: {(times['new_feature_ms']+times['new_fusion_ms'])-(times['old_feature_ms']+times['old_fusion_ms']):+.3f} ms.",
              "No statistical-proof claim is made.","","-"*40,"LIMITATIONS","-"*40,"","- One live session.","- Same user/camera/environment.","- Consecutive frames are correlated.","- P11 historically informed feature redesign.","- No P11 frames used for training.","- No dataset test split used.","- This is deployment validation, not a subject-independent benchmark.","","="*40,"P13 PASS" if completed else "P13 INCOMPLETE","="*40]
    (output/"p13_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


def finalize_p13(frame:pd.DataFrame,config:dict,completed:bool,output:Path):
    if frame.empty:raise RuntimeError("No P13 TEST frames.")
    old_classes=per_class(frame,"old");new_classes=per_class(frame,"new");classes=pd.concat([old_classes,new_classes],ignore_index=True);classes.to_csv(output/"p13_per_class_metrics.csv",index=False,encoding="utf-8-sig")
    old=system_metrics(frame,"old",old_classes);new=system_metrics(frame,"new",new_classes)
    columns=["total_frames","accuracy","macro_precision","macro_recall","macro_f1","weighted_f1","unknown_rate","no_hand_rate","valid_prediction_rate","avg_confidence",
             "avg_inference_ms","median_inference_ms","p95_inference_ms","detected_frames","detected_raw_accuracy","detected_raw_macro_f1","detected_final_accuracy","detected_final_macro_f1","priority_recall_mean","hard3_recall_mean"]
    delta={key:float(new[key])-float(old[key]) for key in columns};pd.DataFrame([{"system":"OLD_15",**old},{"system":"NEW_15",**new},{"system":"DELTA_NEW_MINUS_OLD",**delta}])[["system",*columns]].to_csv(output/"p13_summary.csv",index=False,encoding="utf-8-sig")
    pair=paired(frame);pd.DataFrame([pair]).to_csv(output/"p13_paired_comparison.csv",index=False,encoding="utf-8-sig");class_pair=class_paired(frame);class_pair.to_csv(output/"p13_per_class_paired.csv",index=False,encoding="utf-8-sig")
    save_matrix(enhanced_matrix(frame,"old"),STATES,"P13 OLD 15 final 6x8",output/"p13_old15_confusion_matrix.png");save_matrix(enhanced_matrix(frame,"new"),STATES,"P13 NEW 15 final 6x8",output/"p13_new15_confusion_matrix.png")
    detected=frame[frame.hand_detected.astype(bool)];labels=list(CLASS_NAMES)
    for system,path in (("old","p13_old15_raw_confusion.png"),("new","p13_new15_raw_confusion.png")):
        matrix=confusion_matrix(detected.ground_truth,detected[f"{system}_raw_pred"],labels=labels);save_matrix(matrix,labels,f"P13 {system.upper()} detected raw",output/path)
    width=.36;x=np.arange(3);fig,axis=plt.subplots(figsize=(8,5));keys=("accuracy","macro_f1","valid_prediction_rate")
    axis.bar(x-width/2,[old[k] for k in keys],width,label="OLD 15");axis.bar(x+width/2,[new[k] for k in keys],width,label="NEW 15");axis.set_xticks(x,("Accuracy","Macro F1","Valid prediction"));axis.set_ylim(0,1.05);axis.legend();axis.grid(axis="y",alpha=.3);fig.tight_layout();fig.savefig(output/"p13_old_vs_new_overall.png",dpi=150);plt.close(fig)
    for metric,path,title in (("final_recall","p13_old_vs_new_per_class_recall.png","Final recall"),("raw_recall","p13_old_vs_new_raw_recall.png","Detected raw recall")):
        fig,axis=plt.subplots(figsize=(9,5));x=np.arange(6);axis.bar(x-width/2,old_classes[metric],width,label="OLD 15");axis.bar(x+width/2,new_classes[metric],width,label="NEW 15");axis.set_xticks(x,CLASS_NAMES);axis.set_ylim(0,1.05);axis.set_ylabel(title);axis.legend();axis.grid(axis="y",alpha=.3);fig.tight_layout();fig.savefig(output/path,dpi=150);plt.close(fig)
    times=timing(frame);confidence=confidence_analysis(frame);status,reason=verdict(old,new,old_classes,new_classes)
    write_report(output,config,completed,old,new,delta,old_classes,new_classes,pair,class_pair,times,confidence,status,reason)
    return {"old":old,"new":new,"delta":delta,"old_classes":old_classes,"new_classes":new_classes,"paired":pair,"verdict":status,"reason":reason}


def print_console(results,completed):
    old,new,delta=results["old"],results["new"],results["delta"];oc,nc=results["old_classes"],results["new_classes"];pair=results["paired"]
    print("="*40);print("P13 PASS" if completed else "P13 INCOMPLETE");print("="*40);print("\nExperiment:\nOLD 15 vs NEW 15 Same-Frame Live Test\n\nTraining:\nNO\n\nTest split:\nNO\n\nGround truth:\nYES\n\nSame frame:\nYES\n\nShared MediaPipe:\nYES\n\nShared ROI:\nYES\n\nShared P8 CNN logits:\nYES")
    for title,values in (("OLD 15",old),("NEW 15",new)):
        print("\n"+"-"*40+f"\n{title}\n"+"-"*40);print(f"\nLive Accuracy:\n{values['accuracy']:.6f}\n\nMacro F1:\n{values['macro_f1']:.6f}\n\nUnknown Rate:\n{values['unknown_rate']:.6f}\n\nDetected Raw Accuracy:\n{values['detected_raw_accuracy']:.6f}\n\nDetected Raw Macro F1:\n{values['detected_raw_macro_f1']:.6f}\n\nHard3 Recall Mean:\n{values['hard3_recall_mean']:.6f}")
    print("\n"+"-"*40+"\nDELTA NEW - OLD\n"+"-"*40);print(f"\nAccuracy:\n{delta['accuracy']:+.6f}\n\nMacro F1:\n{delta['macro_f1']:+.6f}\n\nUnknown Rate:\n{delta['unknown_rate']:+.6f}\n\nDetected Raw Accuracy:\n{delta['detected_raw_accuracy']:+.6f}\n\nDetected Raw Macro F1:\n{delta['detected_raw_macro_f1']:+.6f}\n\nHard3 Recall Mean:\n{delta['hard3_recall_mean']:+.6f}")
    for metric,title in (("final_recall","FINAL RECALL"),("raw_recall","RAW RECALL")):
        print("\n"+"-"*40+f"\n{title}\n"+"-"*40)
        for name in CLASS_NAMES:print(f"\n{name}:\nOLD {oc.loc[oc['class'].eq(name),metric].iloc[0]:.6f}\nNEW {nc.loc[nc['class'].eq(name),metric].iloc[0]:.6f}")
    print("\n"+"-"*40+"\nPAIRED\n"+"-"*40);print(f"\nOLD only correct:\n{pair['old_only_correct']}\n\nNEW only correct:\n{pair['new_only_correct']}\n\nNet NEW improvement:\n{pair['net_new_improvement']}")
    print("\n"+"-"*40+"\nVERDICT\n"+"-"*40);print(f"\nNEW_15:\n{results['verdict']}\n\nReason:\n{results['reason']}")
    print("\n"+"-"*40+"\nFILES\n"+"-"*40)
    for name in ("p13_report.txt","p13_summary.csv","p13_per_class_metrics.csv","p13_paired_comparison.csv","p13_per_class_paired.csv","p13_frame_predictions.csv","p13_old15_confusion_matrix.png","p13_new15_confusion_matrix.png","p13_old15_raw_confusion.png","p13_new15_raw_confusion.png","p13_old_vs_new_overall.png","p13_old_vs_new_per_class_recall.png","p13_old_vs_new_raw_recall.png"):print(f"outputs/p13/{name}")
    print("\n"+"="*40)
