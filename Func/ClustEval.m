function [ACC, NMI, ARI, PUR, F1S] = ClustEval(Y, predY)
%CLUSTEVAL Evaluate hard cluster assignments against class labels.
%   [ACC,NMI,ARI,PUR,F1S] = ClustEval(Y,predY) takes true labels first.
%   Y and predY are nonempty numeric or logical vectors of equal length.
%   Requires MATLAB R2019a or newer for matchpairs.
% Copyright (c) 2026 Zhoumin Lu
% SPDX-License-Identifier: MIT

validateattributes(Y, {'numeric','logical'}, {'vector','nonempty','real','finite'});
validateattributes(predY, {'numeric','logical'}, {'vector','nonempty','real','finite','numel',numel(Y)});
[~,~,i] = unique(Y(:));
[~,~,j] = unique(predY(:));
n = numel(i);
a = accumarray(i,1);
b = accumarray(j,1);
ka = numel(a);
kb = numel(b);

% Identical trivial partitions score 1. Avoid an n-by-n singleton table.
if (ka == 1 && kb == 1) || (ka == n && kb == n)
    ACC = 1; NMI = 1; ARI = 1; PUR = 1; F1S = 1;
    return
end
H = @(s) -sum((s/n).*log2(s/n));
if ka == n || kb == n
    ACC = min(ka,kb)/n;
    NMI = min(H(a),H(b))/log2(n);
    ARI = 0;
    PUR = kb/n;
    F1S = 0;
    return
end

% Counts by true class (rows) and predicted cluster (columns).
G = accumarray([i,j],1,[ka,kb]);
pairs = matchpairs(G,0,'max');
ACC = sum(G(sub2ind([ka,kb],pairs(:,1),pairs(:,2))))/n;
PUR = sum(max(G,[],1))/n;

% Only observed cells contribute to mutual information.
[r,c,x] = find(G);
x = x(:);
MI = sum((x/n).*log2((n*x)./(a(r(:)).*b(c(:)))));
NMI = min(1,max(0,MI/max(H(a),H(b))));

% Pair counts give both ARI and F1S without enumerating pairs.
choose2 = @(s) sum(s.*(s-1))/2;
tp = choose2(x);
actual = choose2(a);
predicted = choose2(b);
expected = actual*predicted/choose2(n);
ARI = (tp-expected)/((actual+predicted)/2-expected);
F1S = 2*tp/(actual+predicted);
end
