clc;
clear;
close all;

%% ============================================================
% REAL-TIME EYE CLASSIFICATION USING eyeModel3
%
% CLOSED = 0
% OPEN   = 1
%
% eyeModel3 expects 2020 features:
% HOG   = 1764
% Pixels = 256
%
% Camera is NOT mirrored.
%
% Image-left  = person's RIGHT eye
% Image-right = person's LEFT eye
% ============================================================


%% ============================================================
% 1. LOAD MODEL
% ============================================================

load('Model/eyeModel3.mat','eyeModel3');

disp('eyeModel3 loaded successfully.');


%% ============================================================
% 2. START CAMERA
% ============================================================

cam = webcam;


%% ============================================================
% 3. CAMERA RESOLUTION
% ============================================================

availableRes = cam.AvailableResolutions;

if any(strcmp(availableRes,'640x480'))

    cam.Resolution = '640x480';

end

disp(['Camera resolution: ',cam.Resolution]);


%% ============================================================
% 4. FACE DETECTOR
% ============================================================

faceDetector = vision.CascadeObjectDetector();


%% ============================================================
% 5. EYE PAIR DETECTOR
% ============================================================

eyePairDetector = ...
    vision.CascadeObjectDetector('EyePairBig');


%% ============================================================
% 6. LAG REDUCTION
% ============================================================

% Process every 2nd frame

processEvery = 2;

frameNumber = 0;


%% ============================================================
% 7. EYE POSITION SMOOTHING
% ============================================================

previousEyePair = [];

alpha = 0.7;

missingEyeFrames = 0;

maxMissingEyeFrames = 5;


%% ============================================================
% 8. MAJORITY VOTING
% ============================================================

historyLength = 7;

closedVotesRequired = 4;


%% ============================================================
% 9. INITIAL HISTORY
% ============================================================

% OPEN   = 1
% CLOSED = 0

rightHistory = ones(1,historyLength);

leftHistory = ones(1,historyLength);


%% ============================================================
% 10. INITIAL STATUS
% ============================================================

rightStatus = 'OPEN';

leftStatus = 'OPEN';


%% ============================================================
% 11. INITIAL DETECTIONS
% ============================================================

face = [];

detectedEyePair = [];

faceImage = [];


%% ============================================================
% 12. CREATE FIGURE
% ============================================================

fig = figure( ...
    'Name','Real-Time Eye Classification - eyeModel3', ...
    'NumberTitle','off', ...
    'CloseRequestFcn',@closeCamera);


%% ============================================================
% 13. MAIN LOOP
% ============================================================

try

    while ishandle(fig)


        %% ====================================================
        % CAPTURE FRAME
        % ====================================================

        frame = snapshot(cam);

        frameNumber = frameNumber + 1;


        %% ====================================================
        % PROCESS EVERY 2ND FRAME
        % ====================================================

        if mod(frameNumber,processEvery) == 0


            %% =================================================
            % FACE DETECTION
            % =================================================

            faceBox = step( ...
                faceDetector, ...
                frame);


            %% =================================================
            % FACE FOUND
            % =================================================

            if ~isempty(faceBox)


                %% =============================================
                % SELECT LARGEST FACE
                % =============================================

                [~,faceIndex] = max( ...
                    faceBox(:,3).*faceBox(:,4));

                face = faceBox(faceIndex,:);


                %% =============================================
                % CROP FACE
                % =============================================

                faceImage = imcrop( ...
                    frame, ...
                    face);


                %% =============================================
                % CHECK FACE IMAGE
                % =============================================

                if isempty(faceImage)

                    detectedEyePair = [];

                    continue;

                end


                %% =============================================
                % DETECT EYE PAIR
                % =============================================

                eyePair = step( ...
                    eyePairDetector, ...
                    faceImage);


                %% =============================================
                % EYE PAIR FOUND
                % =============================================

                if ~isempty(eyePair)


                    %% Select largest eye pair

                    [~,eyeIndex] = max( ...
                        eyePair(:,3).*eyePair(:,4));

                    detectedEyePair = ...
                        eyePair(eyeIndex,:);


                    %% =========================================
                    % SMOOTH EYE POSITION
                    % =========================================

                    if isempty(previousEyePair)

                        previousEyePair = ...
                            detectedEyePair;

                    else

                        previousEyePair = ...
                            alpha * previousEyePair + ...
                            (1-alpha) * detectedEyePair;

                    end

                    missingEyeFrames = 0;


                else


                    %% =========================================
                    % EYE PAIR NOT FOUND
                    % =========================================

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
                % PROCESS EYES
                % =================================================

                if ~isempty(detectedEyePair)


                    %% =============================================
                    % EYE PAIR COORDINATES
                    % =============================================

                    x = detectedEyePair(1);
                    y = detectedEyePair(2);
                    w = detectedEyePair(3);
                    h = detectedEyePair(4);


                    %% =============================================
                    % RIGHT EYE
                    %
                    % Image-left = person's RIGHT eye
                    % =============================================

                    rightEyeBox = [ ...
                        round(x + 0.02*w), ...
                        round(y + 0.05*h), ...
                        round(0.46*w), ...
                        round(0.90*h)];


                    %% =============================================
                    % LEFT EYE
                    %
                    % Image-right = person's LEFT eye
                    % =============================================

                    leftEyeBox = [ ...
                        round(x + 0.52*w), ...
                        round(y + 0.05*h), ...
                        round(0.46*w), ...
                        round(0.90*h)];


                    %% =============================================
                    % CROP RIGHT EYE SAFELY
                    % =============================================

                    rightEye = safeCrop( ...
                        faceImage, ...
                        rightEyeBox);


                    %% =============================================
                    % CROP LEFT EYE SAFELY
                    % =============================================

                    leftEye = safeCrop( ...
                        faceImage, ...
                        leftEyeBox);


                    %% =============================================
                    % CHECK WHETHER EYES ARE VALID
                    % =============================================

                    if ~isempty(rightEye) && ...
                            ~isempty(leftEye)


                        %% =====================================
                        % EXTRACT RIGHT EYE FEATURES
                        % =====================================

                        rightFeature = ...
                            extractEyeFeature(rightEye);


                        %% =====================================
                        % EXTRACT LEFT EYE FEATURES
                        % =====================================

                        leftFeature = ...
                            extractEyeFeature(leftEye);


                        %% =====================================
                        % CLASSIFY RIGHT EYE
                        % =====================================

                        rightPrediction = predict( ...
                            eyeModel3, ...
                            rightFeature);


                        %% =====================================
                        % CLASSIFY LEFT EYE
                        % =====================================

                        leftPrediction = predict( ...
                            eyeModel3, ...
                            leftFeature);


                        %% =====================================
                        % CONVERT PREDICTIONS
                        % =====================================

                        rightPrediction = ...
                            convertPrediction(rightPrediction);


                        leftPrediction = ...
                            convertPrediction(leftPrediction);


                        %% =====================================
                        % UPDATE HISTORY
                        % =====================================

                        rightHistory = [ ...
                            rightHistory(2:end), ...
                            rightPrediction];


                        leftHistory = [ ...
                            leftHistory(2:end), ...
                            leftPrediction];


                        %% =====================================
                        % COUNT CLOSED VOTES
                        % =====================================

                        rightClosedVotes = ...
                            sum(rightHistory == 0);


                        leftClosedVotes = ...
                            sum(leftHistory == 0);


                        %% =====================================
                        % RIGHT EYE STATUS
                        % =====================================

                        if rightClosedVotes >= ...
                                closedVotesRequired

                            rightStatus = 'CLOSED';

                        else

                            rightStatus = 'OPEN';

                        end


                        %% =====================================
                        % LEFT EYE STATUS
                        % =====================================

                        if leftClosedVotes >= ...
                                closedVotesRequired

                            leftStatus = 'CLOSED';

                        else

                            leftStatus = 'OPEN';

                        end

                    end

                end

            else


                %% =============================================
                % NO FACE
                % =============================================

                face = [];

                detectedEyePair = [];

            end

        end


        %% ====================================================
        % DISPLAY FRAME
        % ====================================================

        imshow(frame);

        hold on;


        %% ====================================================
        % DRAW FACE
        % ====================================================

        if ~isempty(face)


            rectangle( ...
                'Position',face, ...
                'EdgeColor','g', ...
                'LineWidth',2);


            %% =================================================
            % DRAW EYES
            % =================================================

            if ~isempty(detectedEyePair)


                x = detectedEyePair(1);
                y = detectedEyePair(2);
                w = detectedEyePair(3);
                h = detectedEyePair(4);


                %% Right eye box

                rightEyeBox = [ ...
                    round(x + 0.02*w), ...
                    round(y + 0.05*h), ...
                    round(0.46*w), ...
                    round(0.90*h)];


                %% Left eye box

                leftEyeBox = [ ...
                    round(x + 0.52*w), ...
                    round(y + 0.05*h), ...
                    round(0.46*w), ...
                    round(0.90*h)];


                %% Draw boxes only if faceImage exists

                if ~isempty(faceImage)


                    rightEyeBox = ...
                        makeValidBox( ...
                        rightEyeBox, ...
                        size(faceImage));


                    leftEyeBox = ...
                        makeValidBox( ...
                        leftEyeBox, ...
                        size(faceImage));


                    %% Convert to original frame coordinates

                    rightEyeOriginal = [ ...
                        face(1) + rightEyeBox(1), ...
                        face(2) + rightEyeBox(2), ...
                        rightEyeBox(3), ...
                        rightEyeBox(4)];


                    leftEyeOriginal = [ ...
                        face(1) + leftEyeBox(1), ...
                        face(2) + leftEyeBox(2), ...
                        leftEyeBox(3), ...
                        leftEyeBox(4)];


                    %% Right eye rectangle

                    rectangle( ...
                        'Position', ...
                        rightEyeOriginal, ...
                        'EdgeColor','b', ...
                        'LineWidth',2);


                    %% Left eye rectangle

                    rectangle( ...
                        'Position', ...
                        leftEyeOriginal, ...
                        'EdgeColor','b', ...
                        'LineWidth',2);

                end

            end


            %% =================================================
            % RIGHT EYE TEXT
            % =================================================

            text( ...
                face(1), ...
                max(1,face(2)-45), ...
                ['RIGHT EYE: ',rightStatus], ...
                'Color','b', ...
                'FontSize',12, ...
                'FontWeight','bold');


            %% =================================================
            % LEFT EYE TEXT
            % =================================================

            text( ...
                face(1), ...
                max(1,face(2)-23), ...
                ['LEFT EYE: ',leftStatus], ...
                'Color','b', ...
                'FontSize',12, ...
                'FontWeight','bold');


        else


            %% =================================================
            % FACE NOT DETECTED
            % =================================================

            text(10,40, ...
                'FACE NOT DETECTED', ...
                'Color','r', ...
                'FontSize',12, ...
                'FontWeight','bold');

        end


        %% ====================================================
        % QUIT MESSAGE
        % ====================================================

        text(10,20, ...
            'Close window to stop camera', ...
            'Color','y', ...
            'FontSize',11, ...
            'FontWeight','bold');


        %% ====================================================
        % UPDATE DISPLAY
        % ====================================================

        hold off;

        drawnow limitrate;

    end


catch ME


    %% ========================================================
    % ERROR CLEANUP
    % ========================================================

    clear cam;


    if ishandle(fig)

        delete(fig);

    end


    rethrow(ME);

end


%% ============================================================
% FINAL CLEANUP
% ============================================================

clear cam;


if ishandle(fig)

    delete(fig);

end


%% ============================================================
% FUNCTION 1
% EXTRACT EYE FEATURES
%
% EXACTLY MATCHES eyeModel3 TRAINING
%
% HOG   = 1764
% PIXEL = 256
% TOTAL = 2020
% ============================================================

function features = extractEyeFeature(eyeImage)


    %% Check image

    if isempty(eyeImage)

        error('Eye image is empty.');

    end


    %% Convert RGB to grayscale

    if size(eyeImage,3) == 3

        eyeImage = rgb2gray(eyeImage);

    end


    %% Resize

    eyeImage = imresize( ...
        eyeImage, ...
        [64 64]);


    %% Adaptive histogram equalization

    eyeImage = adapthisteq(eyeImage);


    %% HOG

    hogFeatures = extractHOGFeatures( ...
        eyeImage, ...
        'CellSize',[8 8]);


    %% Pixel features

    pixelFeatures = imresize( ...
        eyeImage, ...
        [16 16]);


    %% Normalize pixels

    pixelFeatures = ...
        double(pixelFeatures(:)) / 255;


    %% Combine

    features = [ ...
        hogFeatures, ...
        pixelFeatures'];

end


%% ============================================================
% FUNCTION 2
% CONVERT MODEL PREDICTION
%
% OPEN   = 1
% CLOSED = 0
% ============================================================

function prediction = convertPrediction(value)


    %% Categorical

    if iscategorical(value)

        value = char(value);

    end


    %% Cell

    if iscell(value)

        value = value{1};

    end


    %% String

    if isstring(value)

        value = lower(strtrim(value));


        if value == "open"

            prediction = 1;

        elseif value == "closed"

            prediction = 0;

        elseif value == "1"

            prediction = 1;

        elseif value == "0"

            prediction = 0;

        else

            error( ...
                ['Unknown prediction: ', ...
                char(value)]);

        end

        return;

    end


    %% Character

    if ischar(value)

        value = lower(strtrim(value));


        if strcmp(value,'open')

            prediction = 1;

        elseif strcmp(value,'closed')

            prediction = 0;

        elseif strcmp(value,'1')

            prediction = 1;

        elseif strcmp(value,'0')

            prediction = 0;

        else

            error( ...
                ['Unknown prediction: ',value]);

        end

        return;

    end


    %% Numeric

    if isnumeric(value)

        if value == 1

            prediction = 1;

        elseif value == 0

            prediction = 0;

        else

            error( ...
                ['Unknown numeric prediction: ', ...
                num2str(value)]);

        end

        return;

    end


    %% Unknown

    error( ...
        ['Unknown prediction type: ', ...
        class(value)]);

end


%% ============================================================
% FUNCTION 3
% SAFE CROP
%
% Prevents EMPTY eye images
% ============================================================

function croppedImage = safeCrop(image,box)


    %% Check input image

    if isempty(image)

        croppedImage = [];

        return;

    end


    %% Image dimensions

    imageHeight = size(image,1);

    imageWidth = size(image,2);


    %% Calculate coordinates

    x1 = round(box(1));

    y1 = round(box(2));

    x2 = round(box(1) + box(3));

    y2 = round(box(2) + box(4));


    %% Clamp coordinates

    x1 = max(1,x1);

    y1 = max(1,y1);

    x2 = min(imageWidth,x2);

    y2 = min(imageHeight,y2);


    %% Check valid region

    if x2 <= x1 || y2 <= y1

        croppedImage = [];

        return;

    end


    %% Crop using array indexing

    croppedImage = ...
        image(y1:y2,x1:x2,:);


end


%% ============================================================
% FUNCTION 4
% MAKE BOX VALID
% ============================================================

function box = makeValidBox(box,imageSize)


    imageHeight = imageSize(1);

    imageWidth = imageSize(2);


    %% X

    box(1) = max(1,box(1));


    %% Y

    box(2) = max(1,box(2));


    %% Width

    box(3) = max(1, ...
        min(box(3),imageWidth-box(1)));


    %% Height

    box(4) = max(1, ...
        min(box(4),imageHeight-box(2)));

end


%% ============================================================
% FUNCTION 5
% CLOSE CAMERA
% ============================================================

function closeCamera(src,~)


    %% Delete figure

    delete(src);


    %% Release camera

    evalin('base','clear cam');

end