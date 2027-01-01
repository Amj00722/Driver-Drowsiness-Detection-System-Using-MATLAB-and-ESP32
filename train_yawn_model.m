clc;
clear;
close all;

%% ============================================================
% TRAIN YAWN MODEL
%
% MOUTH ROI + DSP + AUTOMATIC MOUTH-OPENING THRESHOLD
%
% Dataset:
% Dataset/yawn
% Dataset/no_yawn
%
% ============================================================
%
% Processing:
%
% Full Face
%     ↓
% Grayscale
%     ↓
% Resize 64x64
%     ↓
% Histogram Equalization
%     ↓
% Focused Mouth ROI
%     ↓
% HOG + Pixel Features
%     ↓
% RBF SVM
%
% Additional feature:
%
% Mouth Opening Score
%     ↓
% Automatically calculate threshold
%     ↓
% Save threshold with model
%
% ============================================================


%% ============================================================
% STEP 1: DATASET PATHS
%% ============================================================

yawnFolder = ...
    fullfile('Dataset','yawn');

noYawnFolder = ...
    fullfile('Dataset','no_yawn');


%% ============================================================
% STEP 2: READ DATASET
%% ============================================================

yawnImages = imageDatastore( ...
    yawnFolder, ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames');


noYawnImages = imageDatastore( ...
    noYawnFolder, ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames');


%% Combine

files = [ ...
    yawnImages.Files;
    noYawnImages.Files];


labels = [ ...
    yawnImages.Labels;
    noYawnImages.Labels];


imds = imageDatastore( ...
    files, ...
    'Labels',labels);


%% Display dataset

disp('========================================');
disp('YAWN DATASET');
disp('========================================');

disp(countEachLabel(imds));


%% ============================================================
% STEP 3: PARAMETERS
%% ============================================================

imageSize = [64 64];

mouthSize = [64 64];

cellSize = [8 8];


%% ============================================================
% FOCUSED MOUTH ROI
%
% These coordinates are relative to the normalized face.
%
% x = 18% to 82%
% y = 55% to 93%
%% ============================================================

mouthX = 0.18;

mouthY = 0.55;

mouthW = 0.64;

mouthH = 0.38;


%% ============================================================
% NUMBER OF IMAGES
%% ============================================================

numImages = numel(imds.Files);


%% ============================================================
% PREALLOCATE
%% ============================================================

hogFeatures = [];

pixelFeatures = [];

mouthOpeningScores = zeros(numImages,1);


%% ============================================================
% STEP 4: FEATURE EXTRACTION
%% ============================================================

for i = 1:numImages

    img = readimage(imds,i);


    %% ========================================================
    % GRAYSCALE
    %% ========================================================

    if size(img,3) == 3

        img = rgb2gray(img);

    end


    %% ========================================================
    % RESIZE
    %% ========================================================

    img = imresize( ...
        img, ...
        imageSize);


    %% ========================================================
    % DSP STEP 1
    % ADAPTIVE HISTOGRAM EQUALIZATION
    %% ========================================================

    img = adapthisteq(img);


    %% ========================================================
    % MOUTH ROI
    %% ========================================================

    H = size(img,1);

    W = size(img,2);


    x1 = max( ...
        1, ...
        round(mouthX * W));


    y1 = max( ...
        1, ...
        round(mouthY * H));


    x2 = min( ...
        W, ...
        round((mouthX + mouthW) * W));


    y2 = min( ...
        H, ...
        round((mouthY + mouthH) * H));


    %% Check ROI

    if x2 <= x1 || y2 <= y1

        warning( ...
            'Invalid mouth ROI for image %d', ...
            i);

        continue;

    end


    %% Crop

    mouth = img( ...
        y1:y2, ...
        x1:x2);


    %% Normalize

    mouth = imresize( ...
        mouth, ...
        mouthSize);


    %% ========================================================
    % HOG FEATURES
    %% ========================================================

    hog = extractHOGFeatures( ...
        mouth, ...
        'CellSize',cellSize);


    %% ========================================================
    % PIXEL FEATURES
    %% ========================================================

    mouthDouble = ...
        im2double(mouth);


    smallImg = imresize( ...
        mouthDouble, ...
        [16 16]);


    pixels = ...
        smallImg(:)';


    %% Store

    hogFeatures(i,:) = hog;

    pixelFeatures(i,:) = pixels;


    %% ========================================================
    % MOUTH OPENING SCORE
    %% ========================================================

    mouthOpeningScores(i) = ...
        calculateMouthOpeningScore(mouth);


    %% Progress

    if mod(i,100) == 0

        fprintf( ...
            'Processed %d / %d images\n', ...
            i, ...
            numImages);

    end

end


%% ============================================================
% STEP 5: COMBINE SVM FEATURES
%% ============================================================

features = [ ...
    hogFeatures, ...
    pixelFeatures];


fprintf('\n========================================\n');

fprintf( ...
    'Images            = %d\n', ...
    size(features,1));

fprintf( ...
    'Features          = %d\n', ...
    size(features,2));

fprintf('========================================\n');


%% ============================================================
% STEP 6: REMOVE INVALID ROWS
%% ============================================================

validRows = ...
    all(isfinite(features),2) & ...
    isfinite(mouthOpeningScores);


features = ...
    features(validRows,:);


labels = ...
    labels(validRows);


mouthOpeningScores = ...
    mouthOpeningScores(validRows);


fprintf( ...
    'Valid images = %d\n', ...
    size(features,1));


%% ============================================================
% STEP 7: CALCULATE MOUTH OPENING THRESHOLD
%
% Find the threshold that gives the best separation between
% YAWN and NO-YAWN samples.
%% ============================================================

isYawn = ...
    strcmpi( ...
    string(labels), ...
    "yawn");


isNoYawn = ...
    strcmpi( ...
    string(labels), ...
    "no_yawn");


yawnScores = ...
    mouthOpeningScores(isYawn);


noYawnScores = ...
    mouthOpeningScores(isNoYawn);


%% Candidate thresholds

allScores = ...
    sort(unique(mouthOpeningScores));


bestAccuracy = -inf;


mouthOpenThreshold = median( ...
    mouthOpeningScores);


for k = 1:length(allScores)

    threshold = allScores(k);


    predictedYawn = ...
        mouthOpeningScores >= threshold;


    actualYawn = isYawn;


    tempAccuracy = ...
        mean(predictedYawn == actualYawn);


    if tempAccuracy > bestAccuracy

        bestAccuracy = ...
            tempAccuracy;


        mouthOpenThreshold = ...
            threshold;

    end

end


fprintf('\n========================================\n');

fprintf( ...
    'Mouth opening threshold = %.4f\n', ...
    mouthOpenThreshold);

fprintf( ...
    'Training separation     = %.2f %%\n', ...
    bestAccuracy * 100);

fprintf('========================================\n');


%% ============================================================
% DISPLAY SCORE DISTRIBUTION
%% ============================================================

figure;

histogram( ...
    noYawnScores, ...
    30);

hold on;

histogram( ...
    yawnScores, ...
    30);

xline( ...
    mouthOpenThreshold, ...
    'LineWidth',2);

xlabel('Mouth Opening Score');

ylabel('Number of Images');

title('Mouth Opening Score Distribution');

legend( ...
    'No Yawn', ...
    'Yawn', ...
    'Threshold');

grid on;


%% ============================================================
% STEP 8: TRAIN / TEST SPLIT
%% ============================================================

rng(1);

cv = cvpartition( ...
    labels, ...
    'HoldOut',0.30);


trainIdx = training(cv);

testIdx = test(cv);


XTrain = ...
    features(trainIdx,:);


YTrain = ...
    labels(trainIdx);


XTest = ...
    features(testIdx,:);


YTest = ...
    labels(testIdx);


fprintf('\nTraining images = %d\n', ...
    sum(trainIdx));


fprintf('Testing images  = %d\n', ...
    sum(testIdx));


%% ============================================================
% STEP 9: TRAIN RBF SVM
%% ============================================================

fprintf('\nTraining mouth-based Yawn SVM...\n');


yawnModel = fitcsvm( ...
    XTrain, ...
    YTrain, ...
    'KernelFunction','rbf', ...
    'KernelScale','auto', ...
    'BoxConstraint',10, ...
    'Standardize',true);


%% ============================================================
% STEP 10: TEST SVM
%% ============================================================

YPred = ...
    predict( ...
    yawnModel, ...
    XTest);


accuracy = ...
    mean(YPred == YTest) * 100;


fprintf('\n========================================\n');

fprintf( ...
    'Yawn SVM Accuracy = %.2f %%\n', ...
    accuracy);

fprintf('========================================\n');


%% ============================================================
% STEP 11: CONFUSION MATRIX
%% ============================================================

figure;

confusionchart( ...
    YTest, ...
    YPred);

title( ...
    'Mouth Region - Yawn / No-Yawn');


%% ============================================================
% STEP 12: DISPLAY DSP PIPELINE
%% ============================================================

sampleImage = ...
    readimage(imds,1);


if size(sampleImage,3) == 3

    sampleGray = ...
        rgb2gray(sampleImage);

else

    sampleGray = ...
        sampleImage;

end


sampleResize = ...
    imresize( ...
    sampleGray, ...
    imageSize);


%% Histogram equalization

sampleEqualized = ...
    adapthisteq( ...
    sampleResize);


%% ============================================================
% MOUTH ROI
%% ============================================================

H = size(sampleEqualized,1);

W = size(sampleEqualized,2);


x1 = ...
    max(1,round(mouthX * W));


y1 = ...
    max(1,round(mouthY * H));


x2 = ...
    min(W, ...
    round((mouthX + mouthW) * W));


y2 = ...
    min(H, ...
    round((mouthY + mouthH) * H));


sampleMouth = ...
    sampleEqualized( ...
    y1:y2, ...
    x1:x2);


sampleMouth = ...
    imresize( ...
    sampleMouth, ...
    mouthSize);


%% ============================================================
% DISPLAY PIPELINE
%% ============================================================

figure;


subplot(2,3,1);

imshow(sampleImage);

title('Original Face');


subplot(2,3,2);

imshow(sampleGray);

title('Grayscale');


subplot(2,3,3);

imshow(sampleResize);

title('64 x 64');


subplot(2,3,4);

imshow(sampleEqualized);

title('Histogram Equalization');


subplot(2,3,5);

imshow(sampleMouth);

title('Focused Mouth ROI');


subplot(2,3,6);

axis off;

text(0.1,0.6, ...
    'HOG + Pixel Features', ...
    'FontSize',12, ...
    'FontWeight','bold');


%% ============================================================
% STEP 13: SAVE MODEL
%% ============================================================

if ~exist('Model','dir')

    mkdir('Model');

end


save( ...
    'Model/yawnModel.mat', ...
    'yawnModel', ...
    'mouthX', ...
    'mouthY', ...
    'mouthW', ...
    'mouthH', ...
    'mouthOpenThreshold');


disp(' ');

disp('========================================');

disp('NEW YAWN MODEL SAVED SUCCESSFULLY');

disp('========================================');


%% ============================================================
% LOCAL FUNCTION
% MOUTH OPENING SCORE
%% ============================================================

function score = ...
    calculateMouthOpeningScore(mouth)


%% Convert to double

img = ...
    im2double(mouth);


%% ============================================================
% OTSU THRESHOLD
%
% Dark region represents the mouth cavity.
%% ============================================================

threshold = ...
    graythresh(img);


darkPixels = ...
    img < threshold;


%% ============================================================
% Ignore extreme left/right edges
%% ============================================================

H = size(img,1);

W = size(img,2);


x1 = round(0.15 * W);

x2 = round(0.85 * W);

y1 = round(0.15 * H);

y2 = round(0.90 * H);


centralDark = ...
    darkPixels(y1:y2,x1:x2);


%% ============================================================
% DARK PIXEL RATIO
%% ============================================================

darkRatio = ...
    mean(centralDark(:));


%% ============================================================
% VERTICAL SPREAD OF DARK PIXELS
%% ============================================================

rowCounts = ...
    sum(centralDark,2);


if max(rowCounts) == 0

    verticalSpread = 0;

else

    rows = ...
        find(rowCounts > ...
        0.15 * max(rowCounts));


    if isempty(rows)

        verticalSpread = 0;

    else

        verticalSpread = ...
            (max(rows)-min(rows)+1) / ...
            size(centralDark,1);

    end

end


%% ============================================================
% FINAL MOUTH-OPENING SCORE
%
% Large dark area + large vertical spread
% = more likely to be an open mouth.
%% ============================================================

score = ...
    darkRatio * verticalSpread;


end