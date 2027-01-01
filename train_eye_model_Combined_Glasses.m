
clc;
clear;
close all;

%% =====================================================
%  DRIVER DROWSINESS DETECTION
%  COMBINED HOG + PIXEL FEATURES WITH RBF SVM
%
%  Training:
%    Persons 1-6
%    Kaggle dataset
%    GlassesSubset
%
%  Unseen testing:
%    Person 7 only
%
%  HOG features   = 1764
%  Pixel features = 256
%  Total features = 2020
%% =====================================================

rng(42);

%% 1. DEFINE FOLDERS

personRoot = 'MyEyeData';
kaggleRoot = 'Dataset';
glassesRoot = 'GlassesSubset';
testPersonRoot = fullfile(personRoot, 'Person7');

classes = {'Closed', 'Open'};

%% 2. COLLECT TRAINING DATA

trainPaths = {};
trainLabels = {};

% Persons 1 to 6
for p = 1:6

    personFolder = fullfile(personRoot, ...
        ['Person' num2str(p)]);

    [paths, labels] = collectEyeImages(personFolder, classes);

    trainPaths = [trainPaths; paths];
    trainLabels = [trainLabels; labels];

    fprintf('Person %d training images: %d\n', ...
        p, numel(paths));
end

% Kaggle dataset
[kagglePaths, kaggleLabels] = ...
    collectEyeImages(kaggleRoot, classes);

trainPaths = [trainPaths; kagglePaths];
trainLabels = [trainLabels; kaggleLabels];

fprintf('Kaggle images added: %d\n', numel(kagglePaths));

% Glasses subset
[glassesPaths, glassesLabels] = ...
    collectEyeImages(glassesRoot, classes);

trainPaths = [trainPaths; glassesPaths];
trainLabels = [trainLabels; glassesLabels];

fprintf('Glasses subset images added: %d\n', ...
    numel(glassesPaths));

%% 3. COLLECT PERSON 7 TEST DATA ONLY

[testPaths, testLabels] = ...
    collectEyeImages(testPersonRoot, classes);

if isempty(testPaths)
    error(['No Person 7 test images found. Check that ' ...
           'MyEyeData/Person7 contains Open and Closed folders.']);
end

%% 4. CHECK DATASET COUNTS

fprintf('\n========== DATASET SUMMARY ==========\n');

fprintf('Total training images: %d\n', numel(trainPaths));
fprintf('Total test images:     %d\n', numel(testPaths));

fprintf('\nTraining label counts:\n');
fprintf('Closed: %d\n', sum(strcmp(trainLabels, 'Closed')));
fprintf('Open:   %d\n', sum(strcmp(trainLabels, 'Open')));

fprintf('\nPerson 7 test label counts:\n');
fprintf('Closed: %d\n', sum(strcmp(testLabels, 'Closed')));
fprintf('Open:   %d\n', sum(strcmp(testLabels, 'Open')));

if numel(unique(trainLabels)) < 2
    error('Training data must contain both Closed and Open classes.');
end

if numel(unique(testLabels)) < 2
    error('Person 7 test data must contain both Closed and Open classes.');
end

%% 5. EXTRACT TRAINING FEATURES

fprintf('\nExtracting training features...\n');

XTrain = zeros(numel(trainPaths), 2020);

for i = 1:numel(trainPaths)

    XTrain(i, :) = extractEyeFeatures(trainPaths{i});

    if mod(i, 500) == 0 || i == numel(trainPaths)
        fprintf('Training features: %d / %d\n', ...
            i, numel(trainPaths));
    end
end

YTrain = trainLabels;

%% 6. EXTRACT PERSON 7 TEST FEATURES

fprintf('\nExtracting Person 7 test features...\n');

XTest = zeros(numel(testPaths), 2020);

for i = 1:numel(testPaths)

    XTest(i, :) = extractEyeFeatures(testPaths{i});

    if mod(i, 200) == 0 || i == numel(testPaths)
        fprintf('Test features: %d / %d\n', ...
            i, numel(testPaths));
    end
end

YTest = testLabels;

%% 7. TRAIN RBF SVM

fprintf('\nTraining RBF SVM...\n');

eyeModel = fitcsvm( ...
    XTrain, YTrain, ...
    'KernelFunction', 'rbf', ...
    'KernelScale', 'auto', ...
    'BoxConstraint', 10, ...
    'Standardize', true, ...
    'ClassNames', {'Closed', 'Open'});

fprintf('SVM training completed.\n');

%% 8. PREDICT PERSON 7

fprintf('\nTesting on unseen Person 7...\n');

YPred = predict(eyeModel, XTest);

%% 9. CONFUSION MATRIX

order = {'Closed', 'Open'};

cm = confusionmat(YTest, YPred, 'Order', order);

disp(' ');
disp('Confusion Matrix:');
disp(array2table(cm, ...
    'VariableNames', {'Predicted_Closed', 'Predicted_Open'}, ...
    'RowNames', {'Actual_Closed', 'Actual_Open'}));

%% 10. ACCURACY, PRECISION, RECALL AND F1-SCORE

accuracy = sum(strcmp(YTest, YPred)) / numel(YTest) * 100;

fprintf('\n========== PERSON 7 RESULTS ==========\n');
fprintf('Accuracy = %.2f%%\n', accuracy);

for k = 1:2

    TP = cm(k, k);
    FN = sum(cm(k, :)) - TP;
    FP = sum(cm(:, k)) - TP;

    if TP + FP > 0
        precision = TP / (TP + FP) * 100;
    else
        precision = 0;
    end

    if TP + FN > 0
        recall = TP / (TP + FN) * 100;
    else
        recall = 0;
    end

    if precision + recall > 0
        f1 = 2 * precision * recall / ...
            (precision + recall);
    else
        f1 = 0;
    end

    fprintf('\nClass: %s\n', order{k});
    fprintf('Precision = %.2f%%\n', precision);
    fprintf('Recall    = %.2f%%\n', recall);
    fprintf('F1-score  = %.2f%%\n', f1);
end


%% 11. DISPLAY CONFUSION CHART

figure('Name', 'Person 7 Unseen Test Results');

cm = confusionmat(YTest, YPred, ...
    'Order', {'Closed', 'Open'});

chart = confusionchart(cm, {'Closed', 'Open'});

chart.Title = 'Unseen Person 7 - Eye Classification';
chart.RowSummary = 'row-normalized';
chart.ColumnSummary = 'column-normalized';


%% 12. SAVE THE TRAINED MODEL

if ~exist('Model', 'dir')
    mkdir('Model');
end

modelAccuracy = accuracy;
featureCount = 2020;
hogFeatureCount = 1764;
pixelFeatureCount = 256;

save(fullfile('Model', 'eyeModel_Combined_Glasses.mat'), ...
    'eyeModel', 'modelAccuracy', ...
    'featureCount', 'hogFeatureCount', 'pixelFeatureCount');

fprintf('\nModel saved successfully:\n');
fprintf('Model/eyeModel_Combined_Glasses.mat\n');

%% =====================================================
%  LOCAL FUNCTION 1: COLLECT IMAGES
%% =====================================================

function [paths, labels] = collectEyeImages(rootFolder, classes)

    paths = {};
    labels = {};

    if ~isfolder(rootFolder)
        warning('Folder not found: %s', rootFolder);
        return;
    end

    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif'};

    for c = 1:numel(classes)

        className = classes{c};
        classFolder = fullfile(rootFolder, className);

        if ~isfolder(classFolder)
            warning('Class folder not found: %s', classFolder);
            continue;
        end

        files = [];

        for e = 1:numel(extensions)
            found = dir(fullfile(classFolder, ...
                ['*' extensions{e}]));
            files = [files; found]; %#ok<AGROW>
        end

        for j = 1:numel(files)

            paths{end+1, 1} = fullfile( ...
                files(j).folder, files(j).name); %#ok<AGROW>

            labels{end+1, 1} = className; %#ok<AGROW>
        end
    end
end

%% =====================================================
%  LOCAL FUNCTION 2: HOG + PIXEL FEATURE EXTRACTION
%% =====================================================

function features = extractEyeFeatures(imagePath)

    I = imread(imagePath);

    % Convert RGB images to grayscale
    if ndims(I) == 3
        I = rgb2gray(I);
    end

    % Resize to 64 x 64
    I = imresize(I, [64 64]);

    % Convert to uint8 if needed
    if ~isa(I, 'uint8')
        I = im2uint8(mat2gray(I));
    end

    % Histogram equalization using CLAHE
    I = adapthisteq(I);

    % HOG feature extraction: 1764 features
    hogFeatures = extractHOGFeatures( ...
        I, 'CellSize', [8 8]);

    % Pixel features: resize to 16 x 16 = 256 pixels
    smallImage = imresize(I, [16 16]);
    pixelFeatures = double(smallImage(:))' / 255;

    % Combine HOG and pixel features
    features = [hogFeatures, pixelFeatures];

    % Confirm the expected feature count
    if numel(features) ~= 2020
        error('Expected 2020 features but extracted %d from %s', ...
            numel(features), imagePath);
    end
end
