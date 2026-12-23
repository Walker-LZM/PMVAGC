function [A,Z,info] = Build_Anchor_Graph(X,m,lambda,opts)
% Solve variants of
%
%   min_{A,Z} ||X - Z*A||_F^2 + lambda ||A||_F^2
%
% with selectable constraints:
%
%   opts.aConstraint = 'none'        : standard ridge update for A, default
%   opts.aConstraint = 'orthogonal'  : enforce A*A' = I_m, requires m <= d
%
%   opts.zConstraint = 'simplex'     : enforce Z >= 0 and Z*ones(m,1)=ones(n,1), default
%   opts.zConstraint = 'none'        : remove simplex constraint; Z is unconstrained
%
% Four combinations:
%   1. A free/ridge, Z simplex       : FISTA + row-wise adaptive restart for Z, ridge A update
%   2. A orthogonal, Z simplex       : exact simplex projection Z update + Procrustes A update
%   3. A free/ridge, Z unconstrained : least-squares Z update + ridge A update
%   4. A orthogonal, Z unconstrained : Z = X*A' + Procrustes A update
%
% For the general simplex-Z update:
%   eta = 1 / lambda_max(A*A'), computed directly by eig.
%   FISTA uses row-wise adaptive restart.
%
% Outputs:
%   A      : m x d anchor matrix
%   Z      : n x m anchor graph matrix
%   info   : optimization diagnostics
%
% Copyright (c) 2026 Zhoumin Lu
% SPDX-License-Identifier: MIT

    if nargin < 4
        opts = struct();
    end

    if lambda < 0
        error('lambda must be nonnegative.');
    end

    opts = fillDefaultOptions(opts);

    [n,d] = size(X);

    if strcmp(opts.aConstraint,'orthogonal') && m > d
        error('A*A'' = I_m requires m <= d. Current m = %d, d = %d.', m, d);
    end

    % if strcmp(opts.aConstraint,'none') && strcmp(opts.zConstraint,'none')
    %     warning(['Both A and Z are unconstrained. The model has a scale degeneracy: ', ...
    %              'Z can grow while A shrinks, reducing the ridge term.']);
    % end

    switch lower(opts.precision)
        case 'double'
            X = double(X);
        case 'single'
            X = single(X);
        otherwise
            error('opts.precision must be either ''double'' or ''single''.');
    end

    rng(opts.seed);

    if opts.verbose
        fprintf('Flexible-constraint subspace solver\n');
        fprintf('n = %d, d = %d, m = %d, lambda = %.3e\n', n, d, m, lambda);
        fprintf('A constraint = %s, Z constraint = %s\n', opts.aConstraint, opts.zConstraint);
        fprintf('FISTA = row-wise adaptive restart, eig-based step size\n');
    end

    % Initialization
    A = projectRowsToStiefel(randn(m,d));
    Z = rand(n,m);
    Z = Z ./ sum(Z,2);

    normX2 = sum(X(:).^2);

    G = Z' * Z;
    B = Z' * X;
    obj0 = computeFullObjective(normX2,G,B,A,lambda);

    info = struct();
    info.obj = nan(opts.maxOuter,1);
    info.relObj = nan(opts.maxOuter,1);
    info.relA = nan(opts.maxOuter,1);
    info.zInner = nan(opts.maxOuter,1);
    info.L = nan(opts.maxOuter,1);
    info.eta = nan(opts.maxOuter,1);
    info.obj0 = obj0;
    info.opts = opts;
    info.constraints = struct('aConstraint',opts.aConstraint,'zConstraint',opts.zConstraint);

    if opts.verbose
        fprintf('Initial objective = %.12e\n', obj0);
        fprintf('Starting alternating optimization...\n');
    end

    objPrev = obj0;
    outerDone = 0;

    for outer = 1:opts.maxOuter
        outerDone = outer;
        Aold = A;

        % ---------------------------------------------------------------
        % 1. Z update with current A.
        % ---------------------------------------------------------------
        [Z,zInfo] = updateZFullMatrix(X,A,Z,opts);

        % ---------------------------------------------------------------
        % 2. A update with new Z.
        % ---------------------------------------------------------------
        G = Z' * Z;
        B = Z' * X;

        A = updateAFromStats(G,B,lambda,opts);

        obj = computeFullObjective(normX2,G,B,A,lambda);

        relObj = abs(objPrev - obj) / max(1,abs(objPrev));
        relA = norm(A(:)-Aold(:)) / max(1,norm(Aold(:)));

        info.obj(outer) = obj;
        info.relObj(outer) = relObj;
        info.relA(outer) = relA;
        info.zInner(outer) = zInfo.innerUsed;
        info.L(outer) = zInfo.L;
        info.eta(outer) = zInfo.eta;

        % if opts.verbose
        %     fprintf('Outer %3d | obj %.12e | relObj %.3e | relA %.3e | Zinner %d | L %.3e | eta %.3e\n', ...
        %             outer, obj, relObj, relA, zInfo.innerUsed, zInfo.L, zInfo.eta);
        % end

        if obj > objPrev * (1 + opts.outerIncreaseWarnTol)
            warning('Objective increased. Inner Z solve may be loose, or the selected constraint combination may be ill-conditioned.');
        end

        if outer >= opts.minOuter && relObj < opts.tolOuter && relA < opts.tolA
            if opts.verbose
                fprintf('Stopping criterion reached at outer iteration %d.\n', outer);
            end
            break;
        end

        objPrev = obj;
    end

    % Final constraint cleanup on Z.
    if strcmp(opts.zConstraint,'simplex')
        if opts.verbose
            fprintf('Final simplex projection on Z...\n');
        end
        Z = projectRowsToSimplex(Z);
    end

    % Optional final A refresh after final Z cleanup.
    if opts.finalUpdateA
        if opts.verbose
            fprintf('Refreshing A once after final Z cleanup...\n');
        end
        G = Z' * Z;
        B = Z' * X;
        A = updateAFromStats(G,B,lambda,opts);
        finalObj = computeFullObjective(normX2,G,B,A,lambda);
    else
        G = Z' * Z;
        B = Z' * X;
        finalObj = computeFullObjective(normX2,G,B,A,lambda);
    end

    if strcmp(opts.zConstraint,'simplex')
        [maxSumErr,minEntry] = simplexViolation(Z);
    else
        maxSumErr = NaN;
        minEntry = NaN;
    end

    if strcmp(opts.aConstraint,'orthogonal')
        orthErr = norm(double(A*A' - eye(m)),'fro');
    else
        orthErr = NaN;
    end

    info.nOuter = outerDone;
    info.obj = info.obj(1:outerDone);
    info.relObj = info.relObj(1:outerDone);
    info.relA = info.relA(1:outerDone);
    info.zInner = info.zInner(1:outerDone);
    info.L = info.L(1:outerDone);
    info.eta = info.eta(1:outerDone);
    info.finalObj = finalObj;
    info.finalMaxRowSumError = maxSumErr;
    info.finalMinEntry = minEntry;
    info.finalAOrthogonalityError = orthErr;

    if opts.verbose
        fprintf('Final objective = %.12e\n', finalObj);
        if strcmp(opts.zConstraint,'simplex')
            fprintf('Final max |sum(Z_i)-1| = %.3e\n', maxSumErr);
            fprintf('Final min entry of Z     = %.3e\n', minEntry);
        end
        if strcmp(opts.aConstraint,'orthogonal')
            fprintf('Final ||A*A'' - I||_F    = %.3e\n', orthErr);
        end
    end
end


% ======================================================================
% Options
% ======================================================================

function opts = fillDefaultOptions(opts)
    opts = setDefault(opts,'precision','double');
    opts = setDefault(opts,'seed',1);
    opts = setDefault(opts,'verbose',false);

    % Constraint choices.
    opts = setDefault(opts,'aConstraint','none');
    opts = setDefault(opts,'zConstraint','simplex');
    opts.aConstraint = canonicalAConstraint(opts.aConstraint);
    opts.zConstraint = canonicalZConstraint(opts.zConstraint);
    opts = setDefault(opts,'zOrthogonalDirect',true);
    opts = setDefault(opts,'zUnconstrainedRcondTol',1e-12);
    opts = setDefault(opts,'zUnconstrainedRidge',0);

    % Alternating optimization.
    opts = setDefault(opts,'maxOuter',50);
    opts = setDefault(opts,'minOuter',5);
    opts = setDefault(opts,'tolOuter',1e-5);
    opts = setDefault(opts,'tolA',1e-5);
    opts = setDefault(opts,'outerIncreaseWarnTol',1e-8);
    opts = setDefault(opts,'finalUpdateA',true);
    opts = setDefault(opts,'aUpdateRcondTol',1e-12);

    % Z-FISTA options.
    opts = setDefault(opts,'zInnerIters',30);
    opts = setDefault(opts,'zTol',1e-5);
    opts = setDefault(opts,'zStopEvery',10);
    opts = setDefault(opts,'lipschitzFloor',1e-12);
    opts.zStopEvery = max(1,opts.zStopEvery);
end


function s = setDefault(s,name,value)
    if ~isfield(s,name) || isempty(s.(name))
        s.(name) = value;
    end
end


function c = canonicalAConstraint(c)
    c = lower(strtrim(char(c)));
    switch c
        case {'none','free','unconstrained','ridge','standard'}
            c = 'none';
        case {'orthogonal','orth','roworthogonal','row-orthogonal','aat=i','aati','stiefel'}
            c = 'orthogonal';
        otherwise
            error('Unknown opts.aConstraint: %s. Use ''none'' or ''orthogonal''.', c);
    end
end


function c = canonicalZConstraint(c)
    c = lower(strtrim(char(c)));
    switch c
        case {'simplex','probability','prob','rowstochastic','row-stochastic'}
            c = 'simplex';
        case {'none','free','unconstrained','ls','least-squares'}
            c = 'none';
        otherwise
            error('Unknown opts.zConstraint: %s. Use ''simplex'' or ''none''.', c);
    end
end


% ======================================================================
% Initialization helper
% ======================================================================

function A = projectRowsToStiefel(A)
    className = class(A);
    [U,~,V] = svd(double(A),'econ');
    A = U * V';
    A = cast(A,className);
end


% ======================================================================
% Full-matrix Z update
% ======================================================================

function [Z,info] = updateZFullMatrix(X,A,Z,opts)
    H = A * A';
    H = 0.5 * (H + H');
    Q = X * A';

    info = struct();
    info.L = NaN;
    info.eta = NaN;
    info.innerUsed = 1;

    % Z unconstrained: exact least-squares update.
    if strcmp(opts.zConstraint,'none')
        Z = solveUnconstrainedZ(Q,H,opts,class(X));
        return;
    end

    % Z simplex + A row-orthogonal: exact projection because H = I.
    if strcmp(opts.aConstraint,'orthogonal') && opts.zOrthogonalDirect
        Z = projectRowsToSimplex(Q);
        info.L = 1;
        info.eta = 1;
        return;
    end

    % General simplex Z update by FISTA with adaptive restart and eig-based step size.
    [L,eta] = fistaStepFromEig(H,opts,class(X));
    [Z,innerUsed] = solveZFISTAFull(Q,H,Z,eta,opts);

    info.L = L;
    info.eta = double(eta);
    info.innerUsed = innerUsed;

    Z = projectRowsToSimplex(Z);
end


function Z = solveUnconstrainedZ(Q,H,opts,className)
% Solve Z*H = Q. If H is singular, use the Moore-Penrose pseudoinverse.

    m = size(H,1);
    Hs = H;

    if opts.zUnconstrainedRidge > 0
        Hs = Hs + opts.zUnconstrainedRidge * eye(m,class(H));
    end

    Hs = 0.5 * (Hs + Hs');

    if rcond(double(Hs)) < opts.zUnconstrainedRcondTol
        Z = double(Q) * pinv(double(Hs));
        Z = cast(Z,className);
    else
        Z = Q / Hs;
    end
end


function [L,eta] = fistaStepFromEig(H,opts,className)
% Compute eta = 1 / lambda_max(H) directly by eig.

    Hd = double(H);
    Hd = 0.5 * (Hd + Hd');
    ev = eig(Hd);
    L = max(real(ev));

    if ~isfinite(L) || L < 0
        error('Computed invalid Lipschitz constant L = %g.', L);
    end

    L = max(double(opts.lipschitzFloor), L);
    eta = cast(1 / L, className);
end


% ======================================================================
% FISTA with row-wise adaptive restart for simplex Z
% ======================================================================

function [Z,innerUsed] = solveZFISTAFull(Q,H,Z0,eta,opts)
    [n,~] = size(Q);

    Z = projectRowsToSimplex(Z0);
    Y = Z;
    t = ones(n,1,class(Q));

    innerUsed = opts.zInnerIters;

    for it = 1:opts.zInnerIters
        Zold = Z;

        G = Y * H - Q;
        Znew = projectRowsToSimplex(Y - eta * G);

        tnew = cast(0.5,class(Q)) * (cast(1,class(Q)) + sqrt(cast(1,class(Q)) + cast(4,class(Q)) * t.^2));
        beta = (t - cast(1,class(Q))) ./ tnew;

        % Row-wise adaptive restart. If the accelerated direction appears
        % misaligned for a row, reset only that row's momentum.
        restartValue = sum((Y - Znew) .* (Znew - Zold), 2);
        restart = restartValue > 0;

        Yacc = Znew + bsxfun(@times, beta, (Znew - Zold));
        Y = Yacc;
        Y(restart,:) = Znew(restart,:);

        t = tnew;
        t(restart) = cast(1,class(Q));

        Z = Znew;

        if opts.zTol > 0 && mod(it,opts.zStopEvery) == 0
            Gz = Z * H - Q;
            P = Z - projectRowsToSimplex(Z - eta * Gz);
            res = sqrt(sum(P.^2,2)) / double(eta);
            znorm = max(cast(1,class(Q)), sqrt(sum(Z.^2,2)));
            relRes = res ./ double(znorm);

            if max(relRes) < opts.zTol
                innerUsed = it;
                break;
            end
        end
    end

    Z = projectRowsToSimplex(Z);
end


% ======================================================================
% A update
% ======================================================================

function A = updateAFromStats(G,B,lambda,opts)
    if strcmp(opts.aConstraint,'orthogonal')
        A = solveOrthogonalA(B);
    else
        A = solveRidgeA(G,B,lambda,opts);
    end
end


function A = solveOrthogonalA(C)
    className = class(C);
    [U,~,V] = svd(double(C),'econ');
    A = U * V';
    A = cast(A,className);
end


function A = solveRidgeA(G,B,lambda,opts)
    className = class(B);
    m = size(G,1);
    G = 0.5 * (G + G');
    M = G + lambda * eye(m,className);

    if rcond(double(M)) < opts.aUpdateRcondTol
        A = pinv(double(M)) * double(B);
        A = cast(A,className);
    else
        A = M \ B;
    end
end


% ======================================================================
% Simplex projection
% ======================================================================

function Z = projectRowsToSimplex(U)
    [n,m] = size(U);
    className = class(U);

    [Us,~] = sort(U,2,'descend');
    cssv = cumsum(Us,2) - cast(1,className);
    ind = cast(1:m,className);
    cond = Us - bsxfun(@rdivide,cssv,ind) > 0;

    rho = sum(cond,2);
    rho = max(rho,1);
    theta = cssv(sub2ind([n,m], (1:n)', rho)) ./ cast(rho,className);

    Z = max(bsxfun(@minus,U,theta),0);
    s = sum(Z,2);
    bad = (s <= 0) | ~isfinite(s);

    if any(bad)
        Z(bad,:) = cast(1/m,className);
        s = sum(Z,2);
    end

    Z = bsxfun(@rdivide,Z,s);
end


% ======================================================================
% Objective and diagnostics
% ======================================================================

function obj = computeFullObjective(normX2,G,B,A,lambda)
    recon = normX2 ...
          - 2 * sum(sum(B .* A)) ...
          + sum(sum((G * A) .* A));
    reg = lambda * sum(A(:).^2);
    obj = double(recon + reg);
end


function [maxSumErr,minEntry] = simplexViolation(Z)
    rowSums = sum(Z,2);
    maxSumErr = double(max(abs(rowSums - 1)));
    minEntry = double(min(Z(:)));
end
