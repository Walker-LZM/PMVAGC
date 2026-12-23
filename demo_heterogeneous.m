function model = demo_heterogeneous()
%DEMO_HETEROGENEOUS Run PMVAGC with different anchor counts in three views.
%   This self-contained example generates features locally. The cluster
%   identifiers used to generate the samples are used only for evaluation.
%
% Copyright (c) 2026 Zhoumin Lu
% SPDX-License-Identifier: MIT

oldPath = path;
oldState = rng;
restore = onCleanup(@() restore_session(oldPath,oldState));
root = fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'Func'));
rng(7,'twister');
K = 3;
Y = repelem((1:K)',40);
m = [3 6 9];
dims = [12 16 24];
X = cell(1,numel(m));
for v = 1:numel(m)
    centers = randn(K,dims(v));
    X{v} = centers(Y,:) + 1.1*randn(numel(Y),dims(v));
end
W = cell(size(X));
opts = struct('verbose',false,'seed',1);
for v = 1:numel(X)
    Xv = Normalize(X{v},struct('norm',2));
    [~,W{v}] = Build_Anchor_Graph(Xv,m(v),1e-2,opts);
end
model = PMVAGC_GO(W,K,opts);
[acc,nmi,ari,purity,f1] = ClustEval(Y,model.labels);
fprintf('Synthetic data, %d samples, anchors %s\n',numel(Y),mat2str(m));
fprintf('ACC %.4f   NMI %.4f   ARI %.4f   Purity %.4f   F1 %.4f\n', ...
    acc,nmi,ari,purity,f1);
end

function restore_session(oldPath,oldState)
path(oldPath);
rng(oldState);
end
