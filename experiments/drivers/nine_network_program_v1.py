"""One declared confirmation menu, preserving established mean/blend ordering.

The proposed system is fixed C/FiLM/CMAL. Ordinary controls retain the previous
neural, tree, TiDE and LSTM opportunities. Nested choices are flattened into
their underlying candidates; duplicate endpoints are explicitly counted, not
presented as independent experiments.
"""
from itertools import combinations

from runoff_response.prepared_mixed_study import member_name
from runoff_response.prepared_point_program import FORMAT, validate_program

FAMILIES = dict(N_C="conditional_C",N_R="projected_point_R",N_Z="projected_point_Z",
    N_Huber="unit_huber",N_MSE="ref_mse",N_CMAL="ref_cmal",N_FiLM="entity_film_huber",
    TiDE_S="tide",LSTM_S="forecast_lstm")
BACKGROUND = ("MSE","Huber","FiLM","CMAL")
WEIGHTS = (0.,.25,.5,.75,1.)


def build(seeds, *, component_tree=True):
    seeds=list(seeds)
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("The scientific programme declares three ordered seeds")
    trees=("C_tree","A_tree","Z_tree","R_tree") if component_tree else ("A_tree","Z_tree","R_tree")
    inputs=[member_name(f,s,state) for f in FAMILIES.values() for s in seeds for state in ("S","F")]
    inputs += [f"{p}|{state}" for p in trees for state in ("S","F")]+["B"]
    nodes,outputs,reported,ordinary=[],[],["B"],[]

    def mean(name,parts,*,report=False,control=False):
        nodes.append(dict(name=name,op="mean",inputs=list(parts)))
        outputs.append(name)
        if report: reported.append(name)
        if control: ordinary.append(name)
        return name

    def blend(name,left,right,weight,*,report=False,control=False):
        nodes.append(dict(name=name,op="blend",inputs=[left,right],weights=[weight,weight]))
        outputs.append(name)
        if report: reported.append(name)
        if control: ordinary.append(name)
        return name

    for label,family in FAMILIES.items():
        mean(label,[member_name(family,s) for s in seeds],report=True,control=label!="N_C")
        mean(label+"_F",[member_name(family,s,"F") for s in seeds],report=True)
    for program in trees:
        for state in ("S","F"):
            name=f"{program}|{state}"
            outputs.append(name);reported.append(name)
        if program!="C_tree": ordinary.append(program+"|S")
    outputs.append("B")
    for group in combinations(BACKGROUND,3):
        name="O_"+"_".join(group)
        mean(name,["N_"+g for g in group],report=name=="O_Huber_FiLM_CMAL",control=True)
    mean("O_ALL",["N_"+g for g in ("MSE","Huber","CMAL","FiLM")],control=True)
    for label in ("C","R","Z"):
        groups=[("FiLM","CMAL")] if label=="C" else list(combinations(BACKGROUND,2))
        for group in groups:
            name=label+"_"+"_".join(group)
            mean(name,["N_"+label,*["N_"+g for g in group]],
                 report=group==("FiLM","CMAL"),control=label!="C")
        mean(label+"_FiLM_CMAL_F",["N_"+label+"_F","N_FiLM_F","N_CMAL_F"],report=True)
    mean("O_Huber_FiLM_CMAL_F",["N_Huber_F","N_FiLM_F","N_CMAL_F"],report=True)
    # The original four-family endpoints averaged within each seed first.
    for prefix,background in {"P":("N_MSE","N_Huber","N_CMAL"),
                              "Q":("N_MSE","N_FiLM","N_CMAL")}.items():
        for label in ("C","R","Z"):
            seeded=[]
            for seed in seeds:
                name=f"internal_{prefix}_{label}_s{seed}"
                nodes.append(dict(name=name,op="mean",inputs=[
                    member_name(FAMILIES[key],seed) for key in ("N_"+label,*background)]))
                seeded.append(name)
            mean(prefix+"_"+label,seeded,report=label=="C",control=label!="C")
    # These are the same coarse representative opportunities used in development.
    for representative in ("TiDE","LSTM"):
        for label,library in (("R","R_FiLM_CMAL"),("Z","Z_FiLM_CMAL"),("Huber","O_Huber_FiLM_CMAL")):
            for weight in WEIGHTS:
                name=f"{representative}_{label}_add{int(100*weight)}"
                blend(name,library,representative+"_S",weight,control=True,
                      report=representative=="LSTM" and label=="Huber" and weight==.25)
            mean(f"{representative}_{label}_replace_FiLM",
                 ["N_"+label,representative+"_S","N_CMAL"],control=True)
            mean(f"{representative}_{label}_replace_CMAL",
                 ["N_"+label,"N_FiLM",representative+"_S"],control=True)
    blend("C_LSTM_add25","C_FiLM_CMAL","LSTM_S",.25,report=True)
    # Preserve all established pure-ordinary tree fusion backgrounds. New
    # representative/tree cross-products are deliberately not added here.
    backgrounds=("P_R","P_Z","Q_R","Q_Z","O_MSE_Huber_CMAL","O_MSE_FiLM_CMAL","O_ALL")
    for name in backgrounds:
        for program in ("A_tree","Z_tree","R_tree"):
            for weight in WEIGHTS:
                blend(f"{name}_{program}_w{int(100*weight)}",name,program+"|S",weight,control=True)
    menus=dict(selected_strong_ordinary=list(ordinary))
    if component_tree:
        alternatives=[]
        for weight in WEIGHTS:
            alternatives.append(blend(f"P_C_C_tree_w{int(100*weight)}","P_C","C_tree|S",weight))
        menus["old_component_system"]=alternatives
    program=dict(format=FORMAT,inputs=inputs,nodes=nodes,outputs=outputs)
    validate_program(program)
    return dict(composition=program,menus=menus,report_outputs=reported,
        primary="C_FiLM_CMAL",
        primary_comparisons=[["C_FiLM_CMAL",denominator] for denominator in
                             ("selected_strong_ordinary","R_FiLM_CMAL","Z_FiLM_CMAL")],
        auxiliary_comparisons=[["C_FiLM_CMAL",denominator] for denominator in
            ("O_Huber_FiLM_CMAL","LSTM_Huber_add25","N_C","N_R","N_Z","N_Huber",
             "N_MSE","N_CMAL","N_FiLM","TiDE_S","LSTM_S","A_tree|S","R_tree|S","Z_tree|S","B")]+
            [["C_FiLM_CMAL_F",denominator] for denominator in
             ("R_FiLM_CMAL_F","Z_FiLM_CMAL_F","O_Huber_FiLM_CMAL_F")]+
            ([["C_FiLM_CMAL","old_component_system"]] if component_tree else []),
        ordinary_candidates=len(ordinary),duplicate_endpoint_note=
            "Named candidates include repeated endpoints at weights 0 and 1; they are not independent trials.")
