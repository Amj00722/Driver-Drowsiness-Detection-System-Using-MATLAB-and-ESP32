clc;
clear;
close all;

%% ============================================================
% ML BASED DRIVER DROWSINESS DETECTOR
%
% NO GAUSSIAN FILTER VERSION
%
% Eye model  : eyeModel
% Yawn model : Mouth-based yawnModel
%
% ============================================================
%
% DROWSY IF:
%
% BOTH eyes CLOSED >= 2 seconds
%
% OR
%
% CONFIRMED YAWN >= 1.5 seconds
%
% ============================================================
%
% EYE PIPELINE:
%
% Eye Region
%     ↓
% Grayscale
%     ↓
% Resize 64x64
%     ↓
% Histogram Equalization
%     ↓
% HOG + Pixel Features
%     ↓
% Eye SVM
%
% ============================================================
%
% YAWN PIPELINE:
%
% Full Face
%     ↓
% Grayscale
%     ↓
% Resize 64x64
%     ↓
% Histogram Equalization
%     ↓
% Mouth ROI
%     ↓
% HOG + Pixel Features
%     ↓
% Yawn SVM
%     ↓
% 7-frame Majority Voting
%     ↓
% Mouth Opening Check
%     ↓
% Yawn Confirmation
%     ↓
% 1.5 second timer
%
% ============================================================


%% ============================================================
% LOAD MODELS
%% ============================================================

load('Model/eyeModel_Improved_Glasses.mat','eyeModel');
load('Model/yawnModel.mat');

disp('Final eye model loaded successfully.');
disp('Mouth-based yawn model loaded successfully.');


%% ============================================================
% MODEL FEATURE COUNTS
%% ============================================================

eyeFeatureCount = ...
    size( ...
    eyeModel.SupportVectors, ...
    2);


yawnFeatureCount = ...
    size( ...
    yawnModel.SupportVectors, ...
    2);


disp(['Eye model features  = ', ...
    num2str(eyeFeatureCount)]);


disp(['Yawn model features = ', ...
    num2str(yawnFeatureCount)]);


%% ============================================================
% LOAD MOUTH PARAMETERS FROM YAWN MODEL
%% ============================================================

if ~exist('mouthX','var')

    mouthX = 0.18;

end


if ~exist('mouthY','var')

    mouthY = 0.55;

end


if ~exist('mouthW','var')

    mouthW = 0.64;

end


if ~exist('mouthH','var')

    mouthH = 0.38;

end


if ~exist('mouthOpenThreshold','var')

    error( ...
        ['mouthOpenThreshold was not found in ', ...
        'yawnModel.mat. ', ...
        'Run the new train_yawn_model.m first.']);

end


fprintf( ...
    'Mouth opening threshold = %.4f\n', ...
    mouthOpenThreshold);


%% ============================================================
% ESP32 CONNECTION
%% ============================================================

% Close Arduino Serial Monitor before running this MATLAB program.

esp32Port = "COM3";          % Change if your ESP32 uses another COM port
esp32Baud = 115200;

esp32 = serialport(esp32Port, esp32Baud);

configureTerminator(esp32, "LF");

pause(2);

flush(esp32);

disp('ESP32 connected successfully.');


%% ============================================================
% START CAMERA
%% ============================================================

cam = webcam;


availableRes = ...
    cam.AvailableResolutions;


if any(strcmp( ...
        availableRes, ...
        '640x480'))

    cam.Resolution = ...
        '640x480';

end


disp([ ...
    'Camera resolution: ', ...
    cam.Resolution]);


%% ============================================================
% FACE DETECTOR
%% ============================================================

faceDetector = ...
    vision.CascadeObjectDetector();


%% ============================================================
% EYE PAIR DETECTOR
%% ============================================================

eyePairDetector = ...
    vision.CascadeObjectDetector( ...
    'EyePairBig');


%% ============================================================
% PERFORMANCE
%% ============================================================

processEvery = 2;

frameNumber = 0;


%% ============================================================
% EYE POSITION SMOOTHING
%% ============================================================

previousEyePair = [];

alpha = 0.7;

missingEyeFrames = 0;

maxMissingEyeFrames = 5;


%% ============================================================
% EYE MAJORITY VOTING
%% ============================================================

historyLength = 7;

closedVotesRequired = 4;


% OPEN   = 1
% CLOSED = 0

rightHistory = ...
    ones(1,historyLength);


leftHistory = ...
    ones(1,historyLength);


rightStatus = 'OPEN';

leftStatus = 'OPEN';


%% ============================================================
% YAWN MAJORITY VOTING
%% ============================================================

yawnHistory = ...
    zeros(1,historyLength);


yawnVotesRequired = 4;


%% ============================================================
% YAWN STATUS
%% ============================================================

yawnStatus = ...
    'NO YAWN';


%% ============================================================
% DROWSINESS THRESHOLDS
%% ============================================================

eyeClosedThreshold = 2.0;

yawnThreshold = 1.5;


%% ============================================================
% TIMERS
%% ============================================================

eyeTimerRunning = false;

yawnTimerRunning = false;


eyeStartTime = [];

yawnStartTime = [];


eyeClosedDuration = 0;

yawnDuration = 0;


%% ============================================================
% ESP32 ALERT STATE
%% ============================================================

% Stores the last alert state sent to ESP32.
% This prevents MATLAB from repeatedly sending D every frame.
lastAlertState = "ALERT";


%% ============================================================
% INITIAL VARIABLES
%% ============================================================

face = [];

faceImage = [];

detectedEyePair = [];

rightEyeBox = [];

leftEyeBox = [];


%% ============================================================
% CREATE FIGURE
%% ============================================================

fig = figure( ...
    'Name', ...
    'Driver Drowsiness Detection - No Gaussian', ...
    'NumberTitle','off', ...
    'CloseRequestFcn',@closeCamera);


%% ============================================================
% MAIN LOOP
%% ============================================================

try

    while ishandle(fig)


        %% ====================================================
        % CAPTURE FRAME
        %% ====================================================

        frame = ...
            snapshot(cam);


        frameNumber = ...
            frameNumber + 1;


        %% ====================================================
        % PROCESS EVERY SECOND FRAME
        %% ====================================================

        if mod( ...
                frameNumber, ...
                processEvery) == 0


            %% =================================================
            % FACE DETECTION
            %% =================================================

            faceBoxes = ...
                step( ...
                faceDetector, ...
                frame);


            if ~isempty(faceBoxes)


                %% =============================================
                % SELECT LARGEST FACE
                %% =============================================

                [~,faceIndex] = ...
                    max( ...
                    faceBoxes(:,3).* ...
                    faceBoxes(:,4));


                face = ...
                    faceBoxes(faceIndex,:);


                %% =============================================
                % CROP FACE
                %% =============================================

                faceImage = ...
                    safeCrop( ...
                    frame, ...
                    face);


                if ~isempty(faceImage)


                    %% =========================================
                    % YAWN FEATURE EXTRACTION
                    %% =========================================

                    yawnFeatures = ...
                        extractYawnFeatures( ...
                        faceImage, ...
                        yawnFeatureCount, ...
                        mouthX, ...
                        mouthY, ...
                        mouthW, ...
                        mouthH);


                    %% =========================================
                    % YAWN SVM
                    %% =========================================

                    rawYawnPrediction = ...
                        predict( ...
                        yawnModel, ...
                        yawnFeatures);


                    %% =========================================
                    % CONVERT YAWN LABEL
                    %% =========================================

                    yawnDetected = ...
                        convertYawnPrediction( ...
                        rawYawnPrediction);


                    %% =========================================
                    % UPDATE YAWN HISTORY
                    %% =========================================

                    yawnHistory = ...
                        [ ...
                        yawnHistory(2:end), ...
                        yawnDetected];


                    %% =========================================
                    % YAWN VOTES
                    %% =========================================

                    yawnVotes = ...
                        sum( ...
                        yawnHistory == 1);


                    %% =========================================
                    % YAWN CANDIDATE
                    %% =========================================

                    yawnCandidate = ...
                        yawnVotes >= ...
                        yawnVotesRequired;


                    %% =========================================
                    % EXTRACT CURRENT MOUTH
                    %% =========================================

                    currentMouth = ...
                        extractMouthImage( ...
                        faceImage, ...
                        mouthX, ...
                        mouthY, ...
                        mouthW, ...
                        mouthH);


                    %% =========================================
                    % CALCULATE MOUTH OPENING SCORE
                    %% =========================================

                    if ~isempty(currentMouth)

                        currentMouthScore = ...
                            calculateMouthOpeningScore( ...
                            currentMouth);

                    else

                        currentMouthScore = 0;

                    end


                    %% =========================================
                    % MOUTH OPEN CHECK
                    %% =========================================

                    mouthIsOpen = ...
                        currentMouthScore >= ...
                        mouthOpenThreshold;


                    %% =========================================
                    % FINAL YAWN CONFIRMATION
                    %
                    % BOTH are required:
                    %
                    % 1. SVM majority says YAWN
                    % 2. Mouth opening score says OPEN
                    %% =========================================

                    if yawnCandidate && ...
                            mouthIsOpen

                        yawnStatus = ...
                            'YAWN';

                    else

                        yawnStatus = ...
                            'NO YAWN';

                    end

                end


                %% =================================================
                % EYE PAIR DETECTION
                %% =================================================

                if ~isempty(faceImage)


                    eyePairs = ...
                        step( ...
                        eyePairDetector, ...
                        faceImage);


                    if ~isempty(eyePairs)


                        %% =========================================
                        % SELECT LARGEST EYE PAIR
                        %% =========================================

                        [~,eyeIndex] = ...
                            max( ...
                            eyePairs(:,3).* ...
                            eyePairs(:,4));


                        newEyePair = ...
                            eyePairs(eyeIndex,:);


                        %% =========================================
                        % SMOOTH EYE POSITION
                        %% =========================================

                        if isempty(previousEyePair)

                            previousEyePair = ...
                                newEyePair;

                        else

                            previousEyePair = ...
                                alpha * ...
                                previousEyePair + ...
                                (1-alpha) * ...
                                newEyePair;

                        end


                        detectedEyePair = ...
                            previousEyePair;


                        missingEyeFrames = 0;


                    else


                        %% =========================================
                        % TEMPORARY EYE DETECTOR FAILURE
                        %% =========================================

                        missingEyeFrames = ...
                            missingEyeFrames + 1;


                        if missingEyeFrames <= ...
                                maxMissingEyeFrames && ...
                                ~isempty(previousEyePair)

                            detectedEyePair = ...
                                previousEyePair;

                        else

                            detectedEyePair = [];

                        end

                    end


                    %% =================================================
                    % INDIVIDUAL EYE CLASSIFICATION
                    %% =================================================

                    if ~isempty(detectedEyePair)


                        x = ...
                            detectedEyePair(1);


                        y = ...
                            detectedEyePair(2);


                        w = ...
                            detectedEyePair(3);


                        h = ...
                            detectedEyePair(4);


                        %% =============================================
                        % RIGHT EYE
                        %% =============================================

                        rightEyeBox = [ ...
                            round(x + 0.02*w), ...
                            round(y + 0.05*h), ...
                            round(0.46*w), ...
                            round(0.90*h)];


                        %% =============================================
                        % LEFT EYE
                        %% =============================================

                        leftEyeBox = [ ...
                            round(x + 0.52*w), ...
                            round(y + 0.05*h), ...
                            round(0.46*w), ...
                            round(0.90*h)];


                        %% =============================================
                        % SAFE CROPS
                        %% =============================================

                        rightEye = ...
                            safeCrop( ...
                            faceImage, ...
                            rightEyeBox);


                        leftEye = ...
                            safeCrop( ...
                            faceImage, ...
                            leftEyeBox);


                        %% =============================================
                        % CLASSIFY BOTH EYES
                        %% =============================================

                        if ~isempty(rightEye) && ...
                                ~isempty(leftEye)


                            %% RIGHT FEATURES

                            rightFeatures = ...
                                extractFeaturesForModel( ...
                                rightEye, ...
                                eyeFeatureCount);


                            %% LEFT FEATURES

                            leftFeatures = ...
                                extractFeaturesForModel( ...
                                leftEye, ...
                                eyeFeatureCount);


                            %% RIGHT PREDICTION

                            rawRightPrediction = ...
                                predict( ...
                                eyeModel, ...
                                rightFeatures);


                            %% LEFT PREDICTION

                            rawLeftPrediction = ...
                                predict( ...
                                eyeModel, ...
                                leftFeatures);


                            %% CONVERT

                            rightPrediction = ...
                                convertEyePrediction( ...
                                rawRightPrediction);


                            leftPrediction = ...
                                convertEyePrediction( ...
                                rawLeftPrediction);


                            %% =========================================
                            % UPDATE HISTORY
                            %% =========================================

                            rightHistory = ...
                                [ ...
                                rightHistory(2:end), ...
                                rightPrediction];


                            leftHistory = ...
                                [ ...
                                leftHistory(2:end), ...
                                leftPrediction];


                            %% =========================================
                            % CLOSED VOTES
                            %% =========================================

                            rightClosedVotes = ...
                                sum( ...
                                rightHistory == 0);


                            leftClosedVotes = ...
                                sum( ...
                                leftHistory == 0);


                            %% =========================================
                            % RIGHT STATUS
                            %% =========================================

                            if rightClosedVotes >= ...
                                    closedVotesRequired

                                rightStatus = ...
                                    'CLOSED';

                            else

                                rightStatus = ...
                                    'OPEN';

                            end


                            %% =========================================
                            % LEFT STATUS
                            %% =========================================

                            if leftClosedVotes >= ...
                                    closedVotesRequired

                                leftStatus = ...
                                    'CLOSED';

                            else

                                leftStatus = ...
                                    'OPEN';

                            end

                        end

                    end

                end

            else


                %% =================================================
                % NO FACE
                %% =================================================

                face = [];

                faceImage = [];

                detectedEyePair = [];

                previousEyePair = [];

                missingEyeFrames = 0;


                rightStatus = ...
                    'OPEN';


                leftStatus = ...
                    'OPEN';


                yawnStatus = ...
                    'NO YAWN';


                yawnHistory = ...
                    zeros(1,historyLength);

            end

        end


        %% ====================================================
        % BOTH EYES CLOSED
        %% ====================================================

        bothEyesClosed = ...
            strcmp( ...
            rightStatus,'CLOSED') && ...
            strcmp( ...
            leftStatus,'CLOSED') && ...
            ~isempty(face);


        %% ====================================================
        % EYE TIMER
        %% ====================================================

        if bothEyesClosed


            if ~eyeTimerRunning

                eyeStartTime = tic;

                eyeTimerRunning = true;

            end


            eyeClosedDuration = ...
                toc(eyeStartTime);


        else


            eyeTimerRunning = false;

            eyeStartTime = [];

            eyeClosedDuration = 0;

        end


        %% ====================================================
        % YAWN TIMER
        %% ====================================================

        if strcmp( ...
                yawnStatus,'YAWN') && ...
                ~isempty(face)


            if ~yawnTimerRunning

                yawnStartTime = tic;

                yawnTimerRunning = true;

            end


            yawnDuration = ...
                toc(yawnStartTime);


        else


            yawnTimerRunning = false;

            yawnStartTime = [];

            yawnDuration = 0;

        end


        %% ====================================================
        % FINAL DROWSINESS DECISION
        %% ====================================================

        eyeDrowsy = ...
            eyeClosedDuration >= ...
            eyeClosedThreshold;


        yawnDrowsy = ...
            yawnDuration >= ...
            yawnThreshold;


        if eyeDrowsy || ...
                yawnDrowsy

            systemStatus = ...
                'DROWSY';

        else

            systemStatus = ...
                'ALERT';

        end


        %% ====================================================
        % ESP32 DRIVER ALERT
        %% ====================================================

        currentAlertState = string(systemStatus);

        % Send only when the drowsiness state changes.
        if currentAlertState ~= lastAlertState

            if currentAlertState == "DROWSY"

                writeline(esp32, "D");

                disp("ESP32: DROWSY ALERT SENT");

            else

                writeline(esp32, "N");

                disp("ESP32: NORMAL ALERT CLEARED");

            end

            lastAlertState = currentAlertState;

        end


        %% ====================================================
        % DISPLAY FRAME
        %% ====================================================

        imshow(frame);

        hold on;


        %% ====================================================
        % FACE BOX
        %% ====================================================

        if ~isempty(face)


            rectangle( ...
                'Position', ...
                face, ...
                'EdgeColor','g', ...
                'LineWidth',2);


            %% =============================================
            % EYE BOXES
            %% =============================================

            if ~isempty(detectedEyePair) && ...
                    ~isempty(faceImage)


                rightDrawBox = ...
                    makeValidBox( ...
                    rightEyeBox, ...
                    size(faceImage));


                leftDrawBox = ...
                    makeValidBox( ...
                    leftEyeBox, ...
                    size(faceImage));


                %% RIGHT EYE FRAME POSITION

                rightEyeOriginal = [ ...
                    face(1) + rightDrawBox(1), ...
                    face(2) + rightDrawBox(2), ...
                    rightDrawBox(3), ...
                    rightDrawBox(4)];


                %% LEFT EYE FRAME POSITION

                leftEyeOriginal = [ ...
                    face(1) + leftDrawBox(1), ...
                    face(2) + leftDrawBox(2), ...
                    leftDrawBox(3), ...
                    leftDrawBox(4)];


                %% DRAW RIGHT

                rectangle( ...
                    'Position', ...
                    rightEyeOriginal, ...
                    'EdgeColor','b', ...
                    'LineWidth',2);


                %% DRAW LEFT

                rectangle( ...
                    'Position', ...
                    leftEyeOriginal, ...
                    'EdgeColor','b', ...
                    'LineWidth',2);

            end


            %% =================================================
            % EYE STATUS
            %% =================================================

            text( ...
                face(1), ...
                max(20,face(2)-65), ...
                ['RIGHT EYE: ', ...
                rightStatus], ...
                'Color','b', ...
                'FontSize',11, ...
                'FontWeight','bold');


            text( ...
                face(1), ...
                max(40,face(2)-43), ...
                ['LEFT EYE: ', ...
                leftStatus], ...
                'Color','b', ...
                'FontSize',11, ...
                'FontWeight','bold');


            %% =================================================
            % MOUTH STATUS
            %% =================================================

            if strcmp( ...
                    yawnStatus,'YAWN')

                yawnColor = 'r';

            else

                yawnColor = 'g';

            end


            text( ...
                face(1), ...
                face(2)+face(4)+20, ...
                ['MOUTH: ', ...
                yawnStatus], ...
                'Color', ...
                yawnColor, ...
                'FontSize',11, ...
                'FontWeight','bold');

        end


        %% ====================================================
        % EYE TIMER
        %% ====================================================

        text( ...
            10, ...
            25, ...
            sprintf( ...
            'Eyes Closed: %.2f s', ...
            eyeClosedDuration), ...
            'Color','y', ...
            'FontSize',12, ...
            'FontWeight','bold');


        %% ====================================================
        % YAWN TIMER
        %% ====================================================

        text( ...
            10, ...
            50, ...
            sprintf( ...
            'Yawn Duration: %.2f s', ...
            yawnDuration), ...
            'Color','y', ...
            'FontSize',12, ...
            'FontWeight','bold');


        %% ====================================================
        % SYSTEM STATUS
        %% ====================================================

        if strcmp( ...
                systemStatus,'DROWSY')


            text( ...
                10, ...
                110, ...
                'STATUS: DROWSY', ...
                'Color','r', ...
                'FontSize',18, ...
                'FontWeight','bold');


            %% Reason

            if eyeDrowsy && ...
                    yawnDrowsy


                text( ...
                    10, ...
                    135, ...
                    'Reason: Eyes Closed + Yawn', ...
                    'Color','r', ...
                    'FontSize',12, ...
                    'FontWeight','bold');


            elseif eyeDrowsy


                text( ...
                    10, ...
                    135, ...
                    'Reason: Eyes Closed', ...
                    'Color','r', ...
                    'FontSize',12, ...
                    'FontWeight','bold');


            elseif yawnDrowsy


                text( ...
                    10, ...
                    135, ...
                    'Reason: Yawn', ...
                    'Color','r', ...
                    'FontSize',12, ...
                    'FontWeight','bold');

            end


        else


            text( ...
                10, ...
                110, ...
                'STATUS: ALERT', ...
                'Color','g', ...
                'FontSize',18, ...
                'FontWeight','bold');

        end


        %% ====================================================
        % NO FACE
        %% ====================================================

        if isempty(face)


            text( ...
                10, ...
                165, ...
                'FACE NOT DETECTED', ...
                'Color','r', ...
                'FontSize',12, ...
                'FontWeight','bold');

        end


        %% ====================================================
        % QUIT MESSAGE
        %% ====================================================

        text( ...
            10, ...
            size(frame,1)-15, ...
            'Close window to stop camera', ...
            'Color','y', ...
            'FontSize',10, ...
            'FontWeight','bold');


        hold off;


        drawnow limitrate;


    end


%% ============================================================
% ERROR HANDLING
%% ============================================================

catch ME


    clear cam;
    clear esp32;


    if ishandle(fig)

        delete(fig);

    end


    rethrow(ME);


end


%% ============================================================
% CLEANUP
%% ============================================================

clear cam;
clear esp32;


if ishandle(fig)

    delete(fig);

end


%% ============================================================
% FUNCTION 1
% EYE FEATURE EXTRACTION
%
% NO GAUSSIAN FILTER
%% ============================================================

function features = ...
    extractFeaturesForModel( ...
    imageInput, ...
    expectedFeatures)


if isempty(imageInput)

    error( ...
        'Input image is empty.');

end


%% Grayscale

if size(imageInput,3) == 3

    imageInput = ...
        rgb2gray(imageInput);

end


%% Resize

imageInput = ...
    imresize( ...
    imageInput, ...
    [64 64]);


%% Histogram equalization

imageInput = ...
    adapthisteq( ...
    imageInput);


%% HOG

hogFeatures = ...
    extractHOGFeatures( ...
    imageInput, ...
    'CellSize',[8 8]);


%% Pixel features

pixelFeatures = ...
    imresize( ...
    imageInput, ...
    [16 16]);


pixelFeatures = ...
    double( ...
    pixelFeatures(:))/255;


%% Combine

features = [ ...
    hogFeatures, ...
    pixelFeatures'];


%% Check

if length(features) ~= ...
        expectedFeatures


    error( ...
        ['Eye model expects ', ...
        num2str(expectedFeatures), ...
        ' features but generated ', ...
        num2str(length(features)), ...
        '.']);

end

end


%% ============================================================
% FUNCTION 2
% YAWN FEATURE EXTRACTION
%
% NO GAUSSIAN FILTER
%% ============================================================

function features = ...
    extractYawnFeatures( ...
    imageInput, ...
    expectedFeatures, ...
    mouthX, ...
    mouthY, ...
    mouthW, ...
    mouthH)


mouth = ...
    extractMouthImage( ...
    imageInput, ...
    mouthX, ...
    mouthY, ...
    mouthW, ...
    mouthH);


if isempty(mouth)

    error( ...
        'Unable to extract mouth region.');

end


%% HOG

hogFeatures = ...
    extractHOGFeatures( ...
    mouth, ...
    'CellSize',[8 8]);


%% Pixels

mouthDouble = ...
    im2double(mouth);


smallImg = ...
    imresize( ...
    mouthDouble, ...
    [16 16]);


pixelFeatures = ...
    smallImg(:)';


%% Combine

features = [ ...
    hogFeatures, ...
    pixelFeatures];


%% Check

if length(features) ~= ...
        expectedFeatures


    error( ...
        ['Yawn model expects ', ...
        num2str(expectedFeatures), ...
        ' features but generated ', ...
        num2str(length(features)), ...
        '.']);

end

end


%% ============================================================
% FUNCTION 3
% EXTRACT MOUTH IMAGE
%
% NO GAUSSIAN FILTER
%% ============================================================

function mouth = ...
    extractMouthImage( ...
    imageInput, ...
    mouthX, ...
    mouthY, ...
    mouthW, ...
    mouthH)


mouth = [];


if isempty(imageInput)

    return;

end


%% Grayscale

if size(imageInput,3) == 3

    imageInput = ...
        rgb2gray(imageInput);

end


%% Resize

imageInput = ...
    imresize( ...
    imageInput, ...
    [64 64]);


%% Histogram equalization

imageInput = ...
    adapthisteq( ...
    imageInput);


%% Dimensions

H = size(imageInput,1);

W = size(imageInput,2);


%% Mouth ROI

x1 = ...
    max(1, ...
    round(mouthX * W));


y1 = ...
    max(1, ...
    round(mouthY * H));


x2 = ...
    min(W, ...
    round((mouthX + mouthW) * W));


y2 = ...
    min(H, ...
    round((mouthY + mouthH) * H));


%% Check

if x2 <= x1 || ...
        y2 <= y1

    return;

end


%% Crop

mouth = ...
    imageInput( ...
    y1:y2, ...
    x1:x2);


%% Resize

mouth = ...
    imresize( ...
    mouth, ...
    [64 64]);

end


%% ============================================================
% FUNCTION 4
% MOUTH OPENING SCORE
%
% NO GAUSSIAN FILTER
%% ============================================================

function score = ...
    calculateMouthOpeningScore(mouth)


%% Convert to double

img = ...
    im2double(mouth);


%% =========================================================
% OTSU THRESHOLD
%% =========================================================

threshold = ...
    graythresh(img);


%% Dark pixels

darkPixels = ...
    img < threshold;


%% =========================================================
% CENTRAL MOUTH REGION
%% =========================================================

H = size(img,1);

W = size(img,2);


x1 = round(0.15 * W);

x2 = round(0.85 * W);

y1 = round(0.15 * H);

y2 = round(0.90 * H);


centralDark = ...
    darkPixels( ...
    y1:y2, ...
    x1:x2);


%% =========================================================
% DARK PIXEL RATIO
%% =========================================================

darkRatio = ...
    mean( ...
    centralDark(:));


%% =========================================================
% VERTICAL SPREAD
%% =========================================================

rowCounts = ...
    sum(centralDark,2);


if max(rowCounts) == 0


    verticalSpread = 0;


else


    rows = ...
        find( ...
        rowCounts > ...
        0.15 * max(rowCounts));


    if isempty(rows)


        verticalSpread = 0;


    else


        verticalSpread = ...
            (max(rows) - ...
            min(rows) + 1) / ...
            size(centralDark,1);


    end

end


%% =========================================================
% FINAL SCORE
%% =========================================================

score = ...
    darkRatio * ...
    verticalSpread;


end


%% ============================================================
% FUNCTION 5
% EYE LABEL CONVERSION
%% ============================================================

function prediction = ...
    convertEyePrediction(value)


label = ...
    predictionToText(value);


if strcmpi(label,'open') || ...
        strcmp(label,'1')


    prediction = 1;


elseif strcmpi(label,'closed') || ...
        strcmp(label,'0')


    prediction = 0;


else


    error( ...
        ['Unknown eye prediction: ', ...
        label]);

end

end


%% ============================================================
% FUNCTION 6
% YAWN LABEL CONVERSION
%% ============================================================

function prediction = ...
    convertYawnPrediction(value)


label = lower( ...
    strtrim( ...
    predictionToText(value)));


cleanLabel = ...
    strrep(label,' ','');


cleanLabel = ...
    strrep(cleanLabel,'-','_');


%% Check NO YAWN first

if strcmp(cleanLabel,'no_yawn') || ...
        strcmp(cleanLabel,'noyawn') || ...
        strcmp(cleanLabel,'0')


    prediction = 0;


elseif strcmp(cleanLabel,'yawn') || ...
        strcmp(cleanLabel,'1')


    prediction = 1;


else


    error( ...
        ['Unknown yawn prediction: ', ...
        label]);

end

end


%% ============================================================
% FUNCTION 7
% PREDICTION TO TEXT
%% ============================================================

function textValue = ...
    predictionToText(value)


if iscell(value)

    value = value{1};

end


if iscategorical(value)

    value = char(value);

end


if isstring(value)

    textValue = ...
        char(value);

    return;

end


if ischar(value)

    textValue = ...
        value;

    return;

end


if isnumeric(value)

    textValue = ...
        num2str(value);

    return;

end


if islogical(value)

    textValue = ...
        num2str(double(value));

    return;

end


error( ...
    ['Unsupported prediction type: ', ...
    class(value)]);

end


%% ============================================================
% FUNCTION 8
% SAFE CROP
%% ============================================================

function croppedImage = ...
    safeCrop(imageInput,box)


if isempty(imageInput)

    croppedImage = [];

    return;

end


imageHeight = ...
    size(imageInput,1);


imageWidth = ...
    size(imageInput,2);


x1 = round(box(1));

y1 = round(box(2));


x2 = ...
    round( ...
    box(1) + box(3));


y2 = ...
    round( ...
    box(2) + box(4));


x1 = max(1,x1);

y1 = max(1,y1);

x2 = min(imageWidth,x2);

y2 = min(imageHeight,y2);


if x2 <= x1 || ...
        y2 <= y1


    croppedImage = [];

    return;

end


croppedImage = ...
    imageInput( ...
    y1:y2, ...
    x1:x2, ...
    :);


end


%% ============================================================
% FUNCTION 9
% VALID DISPLAY BOX
%% ============================================================

function box = ...
    makeValidBox(box,imageSize)


imageHeight = ...
    imageSize(1);


imageWidth = ...
    imageSize(2);


box(1) = ...
    max(1,round(box(1)));


box(2) = ...
    max(1,round(box(2)));


box(3) = ...
    max(1, ...
    min( ...
    round(box(3)), ...
    imageWidth-box(1)));


box(4) = ...
    max(1, ...
    min( ...
    round(box(4)), ...
    imageHeight-box(2)));


end


%% ============================================================
% FUNCTION 10
% CLOSE CAMERA
%% ============================================================

function closeCamera(src,~)


delete(src);


evalin( ...
    'base', ...
    'clear cam');


end