function [X, ytrue, c, H, n] = load_multiview_dataset(dataset_name)
%LOAD_MULTIVIEW_DATASET Loads and preprocesses the specified multiview dataset
%   dataset_name: string, e.g., 'digit', 'Yale32', 'Caltech_2', etc.

    switch lower(dataset_name)
        case 'yale32'
            S = load('YALE32.mat');
            Xraw = S.X;
            ytrue = double(S.Y(:));
            [~,~,ytrue] = unique(ytrue);
            H = numel(Xraw); n = numel(ytrue); 
            X = preprocess_views(Xraw, n);
            % S = load('YALE32.mat');      % <-- 改成你的文件名
            % Xraw = S.X;                % 1×H cell
            % ytrue = double(S.Y(:));
            % [~,~,ytrue] = unique(ytrue);
            %
            % H = numel(Xraw);
            % n = numel(ytrue);
            %
            % X = cell(H,1);
            % for h = 1:H
            %     Xh = double(Xraw{h});
            %     if size(Xh,1) ~= n && size(Xh,2) == n
            %         Xh = Xh.';         % d×n -> n×d
            %     end
            %     if size(Xh,1) ~= n
            %         error('View %d samples mismatch: %d vs %d', h, size(Xh,1), n);
            %     end
            %     X{h} = zscore(Xh);     % 强烈建议：稳定 kmeans / 距离尺度
            % end
            %
            % c = numel(unique(ytrue));


        case 'digit'
            S = load('digit.mat');
            ytrue = double(S.truth(:));
            [~,~,ytrue] = unique(ytrue);
            X = {
                zscore(double(S.mfeat_fac));
                zscore(double(S.mfeat_fou));
                zscore(double(S.mfeat_kar))
            };
            H = numel(X); n = size(X{1},1);

        case 'iris'
            A = double(load('iris.mat').data);
            ytrue = A(:,end); [~,~,ytrue] = unique(ytrue);
            X = { zscore(A(:,1:end-1)) };
            H = 1; n = size(X{1},1);

        case 'msrc-v1'
            S = load('MSRC-v1.mat');
            ytrue = double(S.Y(:)); [~,~,ytrue] = unique(ytrue);
            H = numel(S.X); n = numel(ytrue);
            X = preprocess_views(S.X, n);

        case 'caltech101-20'
            S = load('Caltech101-20.mat');
            ytrue = double(S.labels(:)); [~,~,ytrue] = unique(ytrue);
            H = numel(S.data); n = numel(ytrue);
            X = preprocess_views(S.data, n);

        case 'bbcsport'
            S = load('BBCSport.mat');
            ytrue = double(S.truelabel{1}(:)); [~,~,ytrue] = unique(ytrue);
            H = numel(S.data); n = numel(ytrue);
            X = preprocess_views(S.data, n);

        case 'is'
            A = readmatrix('IS.txt', 'Delimiter', {'\t',' '});
            ytrue = A(:,end); [~,~,ytrue] = unique(ytrue);
            data = A(:,1:end-1);
            X = {
                zscore(data(:,1:9));
                zscore(data(:,10:end))
            };
            H = numel(X); n = size(X{1},1);

        case 'mnist'
            S = load('MNIST-10k.mat');
            ytrue = double(S.Y(:)); [~,~,ytrue] = unique(ytrue);
            H = numel(S.X); n = numel(ytrue);
            X = preprocess_views(S.X, n);

        case 'caltech_2'
            S = load('Caltech_2.mat'); D = S.Caltech_2;
            ytrue = double(D.Y(:)); [~,~,ytrue] = unique(ytrue);
            H = numel(D.data); n = numel(ytrue);
            X = preprocess_views(D.data, n);

            % S = load('Caltech_2.mat');
            % D = S.Caltech_2;
            % 
            % Xraw = D.data;
            % ytrue = double(D.Y(:));
            % [~,~,ytrue]= unique(ytrue);
            % c = numel(unique(ytrue));
            % 
            % H = numel(Xraw);
            % n = numel(ytrue);
            % 
            % X= cell(H,1);
            % for h= 1:H
            %     Xh= double(Xraw{h});
            %     if size(Xh,1) ~= n && size(Xh,2) == n, Xh = Xh.'; end
            %     if size(Xh,1) ~= n, error('View %d size mismatch.',h); end
            %     X{h} = zscore(Xh);
            % end

        case 'motion'
            S = load('motion.mat');
            X = {
                zscore(double(S.X_person1'));
                zscore(double(S.X_person2'))
            };
            ytrue = double(S.Y_person1(:)); [~,~,ytrue] = unique(ytrue);
            H = numel(X); n = size(X{1},1);

        case 'corel_image'
            S = load('corel_image.mat');
            ytrue = double(S.labels(:)); [~,~,ytrue] = unique(ytrue);
            H = numel(S.data); n = numel(ytrue);
            X = preprocess_views(S.data, n);

        case 'foresttype'
            Raw = load('foresttype.txt');
            ytrue = Raw(:,end); [~,~,ytrue] = unique(ytrue);
            features = Raw(:,1:end-1);        % n × d
            xmin = min(features, [], 1);
            xmax = max(features, [], 1);
            data = (features - xmin) ./ (xmax - xmin + eps);
            X = {data(:,1:9); data(:,10:end)};
            H = 2; n = size(X{1},1);

        otherwise
            error('Unknown dataset: %s', dataset_name);
    end

    c = numel(unique(ytrue));
end

function X = preprocess_views(Xraw, n)
%PREPROCESS_VIEWS  Enforce n×d per view and z-score standardize (robustly).
%
% Xraw : cell array, each cell is n×d or d×n
% n    : number of samples (rows expected after orientation fix)
%
% Output:
%   X  : cell array, each view is n×d, centered and scaled per column

    H = numel(Xraw);
    X = cell(H,1);

    % Use Statistics Toolbox zscore if available; else do it ourselves.
    hasZscore = (exist('zscore','file') == 2);

    for h = 1:H
        Xh = double(Xraw{h});

        % Enforce n×d (samples in rows)
        if size(Xh,1) ~= n && size(Xh,2) == n
            Xh = Xh.';  % d×n -> n×d
        end
        if size(Xh,1) ~= n
            error('View %d has %d samples, expected %d.', h, size(Xh,1), n);
        end

        % Robust z-score per column
        if hasZscore
            % Statistics Toolbox path (matches your original best results)
            X{h} = zscore(Xh);
        else
            % Toolbox-free z-score, with safeguards.
            mu = mean(Xh, 1, 'omitnan');          % 1×d
            sg = std(Xh, 0, 1, 'omitnan');        % 1×d, N-1 normalization :contentReference[oaicite:1]{index=1}

            % Guard against zero/near-zero std (common in sparse / constant features)
            % Use a scale floor tied to numerical precision and data scale.
            scaleFloor = max(1e-12, 10*eps(max(abs(Xh(:))) + 1));
            sg(sg < scaleFloor) = 1;              % avoid blow-ups; leaves those columns centered only

            X{h} = (Xh - mu) ./ sg;

            % If you want EXACTLY finite output even when Xh has NaNs:
            % X{h} = fillmissing(X{h}, 'constant', 0);
        end
    end
end
