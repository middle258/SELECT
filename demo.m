clear;close all;
data1 = 'IS_base_clustering';
load(data1);

n = 20;
missing_all = [0.1,0.3,0.5,0.7];

gt = y;
members = E;

k = length(unique(gt));

lambda_all = [0.1,0.5,1,5,10];
gamma_all  = 0.1:0.1:1;

[a,b] = size(members); 

anchor_all = k;  % k -1 : k+3
anchor_all = anchor_all(anchor_all >= 1); 
nAnchor = numel(anchor_all);

ACC_mean    = cell(nAnchor, length(missing_all));
ARI_mean    = cell(nAnchor, length(missing_all));
NMI_mean    = cell(nAnchor, length(missing_all));
Purity_mean = cell(nAnchor, length(missing_all));

ACC_std    = cell(nAnchor, length(missing_all));
ARI_std    = cell(nAnchor, length(missing_all));
NMI_std    = cell(nAnchor, length(missing_all));
Purity_std = cell(nAnchor, length(missing_all));

RE_anchor = zeros(8, nAnchor, length(missing_all));

RE_best = zeros(8, length(missing_all));
bestIdx_ACC = zeros(3, length(missing_all));
bestIdx_ARI = zeros(3, length(missing_all));
bestIdx_NMI = zeros(3, length(missing_all));
bestIdx_PUR = zeros(3, length(missing_all));

repet_experiment_fix = 10;
ID = zeros(n, repet_experiment_fix);
for ii = 1:repet_experiment_fix
    zz = RandStream('mt19937ar','Seed',ii);
    RandStream.setGlobalStream(zz);
    indx = randperm(b);
    ID(:,ii) = indx(1:n)';
end

for miss_ind = 1:length(missing_all)

    missing_rate = missing_all(miss_ind);

    id = ones(n,a);
    for id_ind=1:n
        rng(id_ind, 'twister');
        sampled_idx = randperm(a, round(a*missing_rate));
        id(id_ind, sampled_idx') = 0;
    end

    for anchor_ind = 1:nAnchor
        ACC_mean{anchor_ind, miss_ind}    = zeros(length(lambda_all), length(gamma_all));
        ARI_mean{anchor_ind, miss_ind}    = zeros(length(lambda_all), length(gamma_all));
        NMI_mean{anchor_ind, miss_ind}    = zeros(length(lambda_all), length(gamma_all));
        Purity_mean{anchor_ind, miss_ind} = zeros(length(lambda_all), length(gamma_all));

        ACC_std{anchor_ind, miss_ind}    = zeros(length(lambda_all), length(gamma_all));
        ARI_std{anchor_ind, miss_ind}    = zeros(length(lambda_all), length(gamma_all));
        NMI_std{anchor_ind, miss_ind}    = zeros(length(lambda_all), length(gamma_all));
        Purity_std{anchor_ind, miss_ind} = zeros(length(lambda_all), length(gamma_all));
    end

    for anchor_ind = 1:nAnchor

        anchor = anchor_all(anchor_ind);

        for lambda_ind = 1:length(lambda_all)

            lambda = lambda_all(lambda_ind);
            tic

            for gamma_ind = 1:length(gamma_all)

                gamma = gamma_all(gamma_ind);
                repet_experiment = 10;

                ACC_each_i    = zeros(repet_experiment,1);
                ARI_each_i    = zeros(repet_experiment,1);
                NMI_each_i    = zeros(repet_experiment,1);
                Purity_each_i = zeros(repet_experiment,1);

                for i = 1:repet_experiment

                    zz = RandStream('mt19937ar','Seed',i);
                    RandStream.setGlobalStream(zz);
                    indx = randperm(b);

                    EC_end = members(:, ID(:,i));  % Base clustering result

                    g_prev = [];
                    P0 = [];
                    A0 = [];
                    Z0 = [];
                    X_prev = [];
                    T = n;

                    for t = 1:T
                        if t == 1
                            M = Gbe(EC_end(:, t));
                            [P0, A0, Z0] = initial_anchor_incomplete(M', anchor, id(t,:));
                            [Y_cons, g_full, g_cons] = updateConsensusBaseClustersStream_partial(M, g_prev, id(t,:));
                            g_prev = g_full;
                            X_prev = Z0';
                        else
                            M = Gbe(EC_end(:, t));
                            [Y_cons, g_full, g_cons] = updateConsensusBaseClustersStream_partial(M, g_prev, id(t,:));
                            g_prev = g_full;
                            YY_label = build_YY_label_diverse(Y_cons, M, X_prev, anchor);
                            w_t = 1;
                            [P0, A0, Z0, Ht] = solve_INEC_incomplete(w_t, M, anchor, A0, Z0, YY_label, lambda, gamma, id(t,:));
                            X_prev = Z0';
                        end
                    end

                    [U,~,~] = svd(Z0', 'econ');
                    result = myNMIACCwithmean1(U, gt, k);

                    ACC_each_i(i)    = result(1);
                    NMI_each_i(i)    = result(2);
                    Purity_each_i(i) = result(3);
                    ARI_each_i(i)    = result(4);

                end

                ACC_mean{anchor_ind, miss_ind}(lambda_ind, gamma_ind)    = mean(ACC_each_i);
                ARI_mean{anchor_ind, miss_ind}(lambda_ind, gamma_ind)    = mean(ARI_each_i);
                NMI_mean{anchor_ind, miss_ind}(lambda_ind, gamma_ind)    = mean(NMI_each_i);
                Purity_mean{anchor_ind, miss_ind}(lambda_ind, gamma_ind) = mean(Purity_each_i);

                ACC_std{anchor_ind, miss_ind}(lambda_ind, gamma_ind)    = std(ACC_each_i);
                ARI_std{anchor_ind, miss_ind}(lambda_ind, gamma_ind)    = std(ARI_each_i);
                NMI_std{anchor_ind, miss_ind}(lambda_ind, gamma_ind)    = std(NMI_each_i);
                Purity_std{anchor_ind, miss_ind}(lambda_ind, gamma_ind) = std(Purity_each_i);

            end
            toc
        end

        A = ACC_mean{anchor_ind, miss_ind};
        N = NMI_mean{anchor_ind, miss_ind};
        Rr = ARI_mean{anchor_ind, miss_ind};
        P = Purity_mean{anchor_ind, miss_ind};

        [max_acc, idx_acc]    = max(A(:));
        [max_nmi, idx_nmi]    = max(N(:));
        [max_ari, idx_ari]    = max(Rr(:));
        [max_pur, idx_pur]    = max(P(:));

        std_acc = ACC_std{anchor_ind, miss_ind}(idx_acc);
        std_nmi = NMI_std{anchor_ind, miss_ind}(idx_nmi);
        std_ari = ARI_std{anchor_ind, miss_ind}(idx_ari);
        std_pur = Purity_std{anchor_ind, miss_ind}(idx_pur);

        RE_anchor(:, anchor_ind, miss_ind) = [max_acc; std_acc; max_ari; std_ari; max_nmi; std_nmi; max_pur; std_pur];

    end

    best_val = -inf; best_pos = [1;1;1];
    for anchor_ind = 1:nAnchor
        A = ACC_mean{anchor_ind, miss_ind};
        [v, idx] = max(A(:));
        if v > best_val
            best_val = v;
            [li, gi] = ind2sub(size(A), idx);
            best_pos = [anchor_ind; li; gi];
        end
    end
    bestIdx_ACC(:, miss_ind) = best_pos;
    max_acc_all = best_val;
    std_acc_all = ACC_std{best_pos(1), miss_ind}(best_pos(2), best_pos(3));

    best_val = -inf; best_pos = [1;1;1];
    for anchor_ind = 1:nAnchor
        A = NMI_mean{anchor_ind, miss_ind};
        [v, idx] = max(A(:));
        if v > best_val
            best_val = v;
            [li, gi] = ind2sub(size(A), idx);
            best_pos = [anchor_ind; li; gi];
        end
    end
    bestIdx_NMI(:, miss_ind) = best_pos;
    max_nmi_all = best_val;
    std_nmi_all = NMI_std{best_pos(1), miss_ind}(best_pos(2), best_pos(3));

    % ARI
    best_val = -inf; best_pos = [1;1;1];
    for anchor_ind = 1:nAnchor
        A = ARI_mean{anchor_ind, miss_ind};
        [v, idx] = max(A(:));
        if v > best_val
            best_val = v;
            [li, gi] = ind2sub(size(A), idx);
            best_pos = [anchor_ind; li; gi];
        end
    end
    bestIdx_ARI(:, miss_ind) = best_pos;
    max_ari_all = best_val;
    std_ari_all = ARI_std{best_pos(1), miss_ind}(best_pos(2), best_pos(3));

    % Purity
    best_val = -inf; best_pos = [1;1;1];
    for anchor_ind = 1:nAnchor
        A = Purity_mean{anchor_ind, miss_ind};
        [v, idx] = max(A(:));
        if v > best_val
            best_val = v;
            [li, gi] = ind2sub(size(A), idx);
            best_pos = [anchor_ind; li; gi];
        end
    end
    bestIdx_PUR(:, miss_ind) = best_pos;
    max_pur_all = best_val;
    std_pur_all = Purity_std{best_pos(1), miss_ind}(best_pos(2), best_pos(3));

    RE_best(:, miss_ind) = [max_acc_all; std_acc_all; max_ari_all; std_ari_all; max_nmi_all; std_nmi_all; max_pur_all; std_pur_all];

end
