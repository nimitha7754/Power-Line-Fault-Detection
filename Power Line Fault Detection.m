%% ML Training and Fault Type Identification Script for 3-Phase Fault Detection
clc;
clear;
close all;

%% 1. Load dataset
data = readtable('class data.csv');

% Select 80 random samples (if dataset has more than 80 rows)
if height(data) > 7000
    rng(1); % For reproducibility
    idx = randperm(height(data), 7);
    data = data(idx, :);
end

% Display first few rows to verify
head(data)

%% 2. Compute single fault label from G, C, B, A
data.Label = data.G*8 + data.C*4 + data.B*2 + data.A*1;

%% 3. Generate readable Fault Type text from label bits
faultTypeText = strings(height(data),1);

for i = 1:height(data)
    G = data.G(i);
    C = data.C(i);
    B = data.B(i);
    A = data.A(i);
    
    if A==0 && B==0 && C==0 && G==0
        faultTypeText(i) = "Normal Condition";
        continue;
    end
    
    % Identify involved lines
    lines = [];
    if A==1, lines = [lines, "A"]; end
    if B==1, lines = [lines, "B"]; end
    if C==1, lines = [lines, "C"]; end
    
    % Determine fault type
    if G==1 && (A+B+C)==1
        faultTypeText(i) = lines + "-G Fault";
    elseif G==1 && (A+B+C)==2
        faultTypeText(i) = strjoin(lines, "-") + "-G Fault";
    elseif G==1 && (A+B+C)==3
        faultTypeText(i) = "3-Phase-to-Ground Fault";
    elseif G==0 && (A+B+C)==2
        faultTypeText(i) = strjoin(lines, "-") + " Fault";
    elseif G==0 && (A+B+C)==3
        faultTypeText(i) = "3-Phase Fault";
    else
        faultTypeText(i) = "Unknown Fault";
    end
end

data.FaultType = faultTypeText;

%% 4. Display sample of data with fault labels
disp("🔍 Sample of identified fault types:");
disp(data(:, {'Ia','Ib','Ic','Va','Vb','Vc','G','C','B','A','Label','FaultType'}));

%% 5. Select features and target
features = data{:, {'Ia','Ib','Ic','Va','Vb','Vc'}}; % Input features
labels = data.Label;                                 % Numeric target

%% 6. Train Bagged Ensemble (Random Forest) Model
treeEnsemble = fitcensemble(features, labels, ...
    'Method', 'Bag', ...                      % Bagging (Random Forest)
    'NumLearningCycles', 100, ...             % 100 trees
    'Learners', templateTree('MaxNumSplits', 20));

%% 7. Evaluate model performance
cvEnsemble = crossval(treeEnsemble);
classLoss = kfoldLoss(cvEnsemble);
fprintf('Cross-validated classification loss: %.4f\n', classLoss);

%% 8. Save trained model for Simulink
save('ML_Fault_Ensemble.mat', 'treeEnsemble');
disp('✅ Ensemble model saved as ML_Fault_Ensemble.mat');

%% 9. Compute training accuracy
predictedLabels = predict(treeEnsemble, features);
accuracy = sum(predictedLabels == labels) / length(labels);
fprintf('Training accuracy: %.2f%%\n', accuracy*100);

%% 10. Show confusion matrix
figure;
confusionchart(labels, predictedLabels);
title('Confusion Matrix for Fault Detection Model');