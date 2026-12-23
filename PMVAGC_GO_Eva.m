% Copyright (c) 2026 Zhoumin Lu
% SPDX-License-Identifier: MIT
clear;
addpath(genpath('./MVData'));
addpath(genpath('./Func'));

load MSRC-v6
% load NGs    % m = 3*c
% load YouTubeFace10


iter = 1;
opt.norm = 2;
opts.verbose = false;

n = size(X{1},1);
vnum = length(X);
c = length(unique(Y));
m = 1*c;


ACC_tmp = zeros(iter,1);
NMI_tmp = zeros(iter,1);
Pur_tmp = zeros(iter,1);
ARI_tmp = zeros(iter,1);
F1S_tmp = zeros(iter,1);
Time_tmp = zeros(iter,1);


X = cellfun(@(X) Normalize(double(X),opt),X,'UniformOutput',false);


for i = 1:iter
    tic;
    [Anchor, AnchorG, info] = cellfun(@(X) Build_Anchor_Graph(X,m,1e-2,opts),X,'UniformOutput',false);
    model = PMVAGC_GO(AnchorG, c, opts);
    idx = model.labels;
    Time_tmp(i) = toc;
    [ACC_tmp(i), NMI_tmp(i), ARI_tmp(i), Pur_tmp(i),F1S_tmp(i)] = ClustEval(Y, idx);
end

ACC = round([mean(ACC_tmp),std(ACC_tmp)],4);
NMI = round([mean(NMI_tmp),std(NMI_tmp)],4);
ARI = round([mean(ARI_tmp),std(ARI_tmp)],4);
Pur = round([mean(Pur_tmp),std(Pur_tmp)],4);
F1S = round([mean(F1S_tmp),std(F1S_tmp)],4);
Time = round([mean(Time_tmp),std(Time_tmp)],4);

result = [ACC;NMI;ARI;Pur;F1S;Time];

disp(array2table(result, ...
    'VariableNames', {'Mean','Std'}, ...
    'RowNames', {'ACC','NMI','ARI','Purity','F1','Time'}));
