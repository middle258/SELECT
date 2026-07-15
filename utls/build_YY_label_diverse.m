function YY_label = build_YY_label_diverse(Y_cons, M, X_prev, k)

    n_sample = size(M, 1);

    if isempty(Y_cons)
        YY_label = zeros(k, n_sample);
        return;
    end

    if isempty(X_prev)
        X_feat = M;         % n_sample x s_t
    else
        X_feat = X_prev;    % n_sample x d
    end

    idx_sel = select_diverse_consensus(Y_cons, X_feat, k);
    m_sel   = numel(idx_sel);

    YY_label = zeros(k, n_sample);
    if m_sel > 0
        YY_label(1:m_sel, :) = Y_cons(idx_sel, :);
    end
end
