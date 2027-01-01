clc;
clear;
close all;

%% =========================================
%          LOAD TRAINED YAWN MODEL
% ==========================================

load('Model/yawnModel.mat');

disp('Yawn model loaded successfully.');

%% =========================================
%          CONNECT TO CAMERA
% ==========================================

cam = webcam;

%% =========================================
%          CREATE FACE DETECTOR
% ==========================================

faceDetector = vision.CascadeObjectDetector();

%% =========================================
%             CREATE FIGURE
% ==========================================

figure('Name','Real-Time Yawn Classification');

%% =========================================
%              MAIN LOOP
% ==========================================

while true

    %% -------------------------------------
    % Capture camera frame
    % --------------------------------------

    frame = snapshot(cam);

    %% -------------------------------------
    % Detect face
    % --------------------------------------

    faceBox = step(faceDetector,frame);

    %% -------------------------------------
    % Display camera image
    % --------------------------------------

    imshow(frame);
    hold on;

    %% -------------------------------------
    % Check if face detected
    % --------------------------------------

    if ~isempty(faceBox)

        %% Select largest face

        [~,idx] = max( ...
            faceBox(:,3).*faceBox(:,4));

        face = faceBox(idx,:);

        %% ---------------------------------
        % Draw face rectangle
        % ----------------------------------

        rectangle( ...
            'Position',face, ...
            'EdgeColor','g', ...
            'LineWidth',2);

        text( ...
            face(1), ...
            face(2)-5, ...
            'FACE', ...
            'Color','g', ...
            'FontSize',11, ...
            'FontWeight','bold');

        %% ---------------------------------
        % Crop face
        % ----------------------------------

        faceImage = imcrop(frame,face);

        %% =================================
        %      PREPROCESS FACE IMAGE
        % ==================================

        %% Convert to grayscale

        if size(faceImage,3) == 3

            grayFace = rgb2gray(faceImage);

        else

            grayFace = faceImage;

        end

        %% Resize exactly as training

        grayFace = imresize( ...
            grayFace,[64 64]);

        %% Contrast enhancement

        grayFace = adapthisteq(grayFace);

        %% Convert to double

        grayFaceDouble = im2double(grayFace);

        %% =================================
        %          HOG FEATURES
        % ==================================

        hog = extractHOGFeatures( ...
            grayFace, ...
            'CellSize',[8 8]);

        %% =================================
        %          PIXEL FEATURES
        % ==================================

        smallImg = imresize( ...
            grayFaceDouble,[16 16]);

        pixels = smallImg(:)';

        %% =================================
        %        COMBINE FEATURES
        % ==================================

        featureVector = [hog pixels];

        %% =================================
        %          YAWN PREDICTION
        % ==================================

        yawnPrediction = predict( ...
            yawnModel, ...
            featureVector);

        %% Convert prediction to string

        yawnStatus = string(yawnPrediction);

        %% =================================
        %          DISPLAY RESULT
        % ==================================

        if strcmpi(yawnStatus,'yawn')

            displayText = 'YAWN';

            textColor = 'r';

        else

            displayText = 'NO YAWN';

            textColor = 'g';

        end

        %% Display prediction below face

        text( ...
            face(1), ...
            face(2)+face(4)+30, ...
            displayText, ...
            'Color',textColor, ...
            'FontSize',18, ...
            'FontWeight','bold');

    end

    %% -------------------------------------
    % Finish drawing
    % --------------------------------------

    hold off;

    title('Real-Time Yawn Classification');

    drawnow;

    %% =====================================
    %           PRESS Q TO STOP
    % ======================================

    key = get(gcf,'CurrentCharacter');

    if key == 'q'

        break;

    end

end

%% =========================================
%             RELEASE CAMERA
% ==========================================

clear cam;

close all;