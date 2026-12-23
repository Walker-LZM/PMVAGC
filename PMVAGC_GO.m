function model = PMVAGC_GO(Wcell, K, opts)
% Probabilistic Multi-View Anchor Graph Clustering with Gaussian Observation
%
% MODEL
%   pi ~ Dir(alpha0)
%   z_i | pi ~ Cat(pi)
%   tau_v ~ Gamma(a0, b0)
%   w_i^(v) | z_i=k, tau_v ~ N(c_k^(v), tau_v^{-1} I)
%
% INPUTS
%   Wcell : 1 x V or V x 1 cell, Wcell{v} is n x m_v sample-anchor matrix
%   K     : number of clusters
%   opts  : optional struct with fields
%       .alpha0         scalar or 1 x K vector, default 1
%       .a0             Gamma prior shape, default 1
%       .b0             Gamma prior rate, default 1
%       .maxIter        default 80
%       .tol            default 1e-5
%       .verbose        default false
%       .computeELBO    default true
%       .initRep        default 13
%       .initSmooth     default 0.1
%       .useParallel    true/false, default false
%
% OUTPUT
%   model.Phi
%   model.labels
%   model.Ccell
%   model.alpha_tilde
%   model.a_tilde
%   model.b_tilde
%   model.tau_bar
%   model.elbo_history
%   model.parallel_used
%   model.opts
%
% Copyright (c) 2026 Zhoumin Lu
% SPDX-License-Identifier: MIT

    if nargin < 3
        opts = struct();
    end
    opts = resolve_opts(opts, K);

    validateattributes(Wcell, {'cell'}, {'nonempty'}, mfilename, 'Wcell', 1);
    Wcell = reshape(Wcell,1,[]);
    V = numel(Wcell);
    n = size(Wcell{1}, 1);

    for v = 1:V
        Wv = Wcell{v};
        if issparse(Wv)
            Wv = full(Wv);
            Wcell{v} = Wv;
        end
        if size(Wv,1) ~= n
            error('All views must have the same number of rows (samples).');
        end
    end

    % ===== Initialization =====
    [Phi, Ccell] = init(Wcell, K, opts);

    alpha_tilde = opts.alpha0 + sum(Phi, 1);
    a_tilde = zeros(1, V);
    b_tilde = zeros(1, V);
    tau_bar = zeros(1, V);

    Dcell = compute_D_all(Ccell, Wcell, opts.useParallel);

    for v = 1:V
        m_v = size(Wcell{v}, 2);
        weighted_ss = sum(sum(Phi .* Dcell{v}));
        a_tilde(v) = opts.a0 + 0.5 * n * m_v;
        b_tilde(v) = opts.b0 + 0.5 * weighted_ss;
        tau_bar(v) = a_tilde(v) / b_tilde(v);
    end

    elogpi = psi(alpha_tilde) - psi(sum(alpha_tilde));

    if opts.computeELBO
        elbo_history = compute_elbo_freeC(Phi, alpha_tilde, elogpi, a_tilde, b_tilde, tau_bar, ...
            Wcell, Dcell, opts);
        prev_obj = elbo_history;
    else
        elbo_history = [];
    end

    for it = 1:opts.maxIter
        Phi_old = Phi;
        Cold = Ccell;

        % ===== E-step: update q(pi), q(z), q(tau) =====
        alpha_tilde = opts.alpha0 + sum(Phi, 1);
        elogpi = psi(alpha_tilde) - psi(sum(alpha_tilde));

        Xi = repmat(elogpi, n, 1);
        for v = 1:V
            Xi = Xi - 0.5 * tau_bar(v) * Dcell{v};
        end
        Phi = row_softmax(Xi);

        for v = 1:V
            m_v = size(Wcell{v}, 2);
            weighted_ss = sum(sum(Phi .* Dcell{v}));
            a_tilde(v) = opts.a0 + 0.5 * n * m_v;
            b_tilde(v) = opts.b0 + 0.5 * weighted_ss;
            tau_bar(v) = a_tilde(v) / b_tilde(v);
        end

        % ===== M-step: update prototypes C^(v) =====
        Ccell = update_free_C(Phi, Wcell, Ccell, opts.useParallel);

        % Refresh distances after M-step
        Dcell = compute_D_all(Ccell, Wcell, opts.useParallel);

        if opts.computeELBO
            curr_obj = compute_elbo_freeC(Phi, alpha_tilde, elogpi, a_tilde, b_tilde, tau_bar, ...
                Wcell, Dcell, opts);
            elbo_history = [elbo_history; curr_obj]; %#ok<AGROW>
            rel_change = abs(curr_obj - prev_obj) / max(1, abs(prev_obj));
            prev_obj = curr_obj;
        else
            delta_phi = norm(Phi - Phi_old, 'fro') / max(1, norm(Phi_old, 'fro'));
            delta_C = rel_change_C(Ccell, Cold);
            rel_change = max(delta_phi, delta_C);
        end

        if opts.verbose
            if opts.computeELBO
                fprintf('Iter %3d | ELBO %.6e | relchg %.3e\n', it, prev_obj, rel_change);
            else
                fprintf('Iter %3d | relchg %.3e\n', it, rel_change);
            end
        end

        if rel_change < opts.tol && it > 5
            break;
        end
    end

    [~, labels] = max(Phi, [], 2);

    model = struct();
    model.Phi = Phi;
    model.labels = labels;
    model.Ccell = Ccell;
    model.alpha_tilde = alpha_tilde;
    model.a_tilde = a_tilde;
    model.b_tilde = b_tilde;
    model.tau_bar = tau_bar;
    model.elbo_history = elbo_history;
    model.parallel_used = opts.useParallel;
    model.opts = opts;
end

function opts = resolve_opts(opts, K)
    def.alpha0 = 1;
    def.a0 = 1;
    def.b0 = 1;
    def.maxIter = 80;
    def.tol = 1e-5;
    def.verbose = false;
    def.computeELBO = true;
    def.initRep = 13;
    def.initSmooth = 0.1;
    def.useParallel = false;

    fn = fieldnames(def);
    for i = 1:numel(fn)
        if ~isfield(opts, fn{i}) || isempty(opts.(fn{i}))
            opts.(fn{i}) = def.(fn{i});
        end
    end

    validateattributes(opts.alpha0, {'numeric'}, {'vector','real','finite','positive'});
    if isscalar(opts.alpha0)
        opts.alpha0 = opts.alpha0 * ones(1, K);
    else
        opts.alpha0 = reshape(opts.alpha0, 1, []);
        if numel(opts.alpha0) ~= K
            error('opts.alpha0 must be scalar or length K.');
        end
    end

    validateattributes(opts.a0, {'numeric'}, {'scalar','real','finite','positive'});
    validateattributes(opts.b0, {'numeric'}, {'scalar','real','finite','positive'});

    opts.useParallel = logical(opts.useParallel);
end

function [Phi, Ccell] = init(Wcell, K, opts)

    U = cell2mat(Wcell);
    [U,~,~] = svds(U,K);
    [~,~,~,Dist] = kmeans(U,K,'maxiter',200,'replicates',opts.initRep);

    [Phi,~] = max(Dist,[],2);
    Phi = max(Phi-Dist,0);
    Phi(sum(Phi,2) == 0,:) = 1;  % Uniform assignment when all distances are equal.
    Phi = Phi./sum(Phi,2);
    tmp = exprnd(1, size(U,1), K);
    tmp = tmp ./ sum(tmp, 2);
    Phi = (1-opts.initSmooth)*Phi+opts.initSmooth*tmp;

    Ccell = update_free_C(Phi, Wcell, [], false);
end

function Ccell = update_free_C(Phi, Wcell, Cprev, useParallel)
    V = numel(Wcell);
    K = size(Phi, 2);
    Nk = sum(Phi, 1)';

    Ccell = cell(1, V);

    if useParallel
        parfor v = 1:V
            T = Phi' * Wcell{v};
            C = zeros(size(T));
            for k = 1:K
                if Nk(k) > 1e-12
                    C(k,:) = T(k,:) / Nk(k);
                else
                    if ~isempty(Cprev)
                        C(k,:) = Cprev{v}(k,:);
                    else
                        C(k,:) = Wcell{v}(randi(size(Wcell{v},1)), :);
                    end
                end
            end
            Ccell{v} = C;
        end
    else
        for v = 1:V
            T = Phi' * Wcell{v};
            C = zeros(size(T));
            for k = 1:K
                if Nk(k) > 1e-12
                    C(k,:) = T(k,:) / Nk(k);
                else
                    if ~isempty(Cprev)
                        C(k,:) = Cprev{v}(k,:);
                    else
                        C(k,:) = Wcell{v}(randi(size(Wcell{v},1)), :);
                    end
                end
            end
            Ccell{v} = C;
        end
    end
end

function Dcell = compute_D_all(Ccell, Wcell, useParallel)
    V = numel(Ccell);
    Dcell = cell(1, V);
    if useParallel
        parfor v = 1:V
            Dcell{v} = compute_sqdist_to_prototypes(Wcell{v}, Ccell{v});
        end
    else
        for v = 1:V
            Dcell{v} = compute_sqdist_to_prototypes(Wcell{v}, Ccell{v});
        end
    end
end

function D = compute_sqdist_to_prototypes(W, C)
    x2 = sum(W.^2, 2);
    c2 = sum(C.^2, 2)';
    XC = W * C';
    D = bsxfun(@plus, x2, c2) - 2 * XC;
    D = max(D, 0);
end

function P = row_softmax(X)
    X = bsxfun(@minus, X, max(X, [], 2));
    P = exp(X);
    P = bsxfun(@rdivide, P, sum(P, 2) + eps);
end


function rc = rel_change_C(Cnew, Cold)
    if isempty(Cold)
        rc = inf;
        return;
    end
    num = 0; den = 0;
    for v = 1:numel(Cnew)
        num = num + norm(Cnew{v} - Cold{v}, 'fro')^2;
        den = den + norm(Cold{v}, 'fro')^2;
    end
    rc = sqrt(num / max(1, den));
end

function elbo = compute_elbo_freeC(Phi, alpha_tilde, elogpi, a_tilde, b_tilde, tau_bar, ...
    Wcell, Dcell, opts)
    [n, ~] = size(Phi);
    V = numel(Wcell);

    term_pi_prior = gammaln(sum(opts.alpha0)) - sum(gammaln(opts.alpha0)) ...
        + sum((opts.alpha0 - 1) .* elogpi);

    term_z = sum(sum(Phi .* repmat(elogpi, n, 1)));

    term_tau_prior = 0;
    for v = 1:V
        elogtau = psi(a_tilde(v)) - log(b_tilde(v));
        term_tau_prior = term_tau_prior + opts.a0 * log(opts.b0) - gammaln(opts.a0) ...
            + (opts.a0 - 1) * elogtau - opts.b0 * tau_bar(v);
    end

    term_W = 0;
    for v = 1:V
        d_v = size(Wcell{v}, 2);
        Dv = Dcell{v};
        elogtau = psi(a_tilde(v)) - log(b_tilde(v));
        weighted_ss = sum(sum(Phi .* Dv));
        term_W = term_W + 0.5 * n * d_v * elogtau ...
            - 0.5 * n * d_v * log(2*pi) ...
            - 0.5 * tau_bar(v) * weighted_ss;
    end

    eq_log_q_pi = gammaln(sum(alpha_tilde)) - sum(gammaln(alpha_tilde)) ...
        + sum((alpha_tilde - 1) .* elogpi);

    eq_log_q_z = sum(sum(Phi .* log(Phi + eps)));

    eq_log_q_tau = 0;
    for v = 1:V
        H = a_tilde(v) - log(b_tilde(v)) + gammaln(a_tilde(v)) + (1 - a_tilde(v)) * psi(a_tilde(v));
        eq_log_q_tau = eq_log_q_tau - H;
    end

    elbo = term_pi_prior + term_z + term_tau_prior + term_W ...
        - eq_log_q_pi - eq_log_q_z - eq_log_q_tau;
end
