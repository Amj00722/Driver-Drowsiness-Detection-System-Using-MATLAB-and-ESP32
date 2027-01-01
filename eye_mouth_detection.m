clc;
clear;
close all;

cam = webcam;

% Face detector
faceDetector = vision.CascadeObjectDetector();

% Eye detector
eyeDetector = vision.CascadeObjectDetector('EyePairBig');

% Mouth detector
mouthDetector = vision.CascadeObjectDetector('Mouth');

figure('Name','Face, Eye and Mouth Detection');

while true

    % Capture frame
    frame = snapshot(cam);

    % Detect face
    faceBox = step(faceDetector, frame);

    imshow(frame);
    hold on;

    if ~isempty(faceBox)

        % Use largest detected face
        [~,idx] = max(faceBox(:,3).*faceBox(:,4));
        face = faceBox(idx,:);

        % Draw face
        rectangle( ...
            'Position',face, ...
            'EdgeColor','g', ...
            'LineWidth',2);

        % Crop face
        faceImage = imcrop(frame,face);

        % Detect eyes
        eyeBox = step(eyeDetector,faceImage);

        % Detect mouth
        mouthBox = step(mouthDetector,faceImage);

        % Draw eyes
        for k = 1:size(eyeBox,1)

            box = eyeBox(k,:);

            box(1) = box(1) + face(1);
            box(2) = box(2) + face(2);

            rectangle( ...
                'Position',box, ...
                'EdgeColor','b', ...
                'LineWidth',2);

        end

        % Draw mouth
        for k = 1:size(mouthBox,1)

            box = mouthBox(k,:);

            box(1) = box(1) + face(1);
            box(2) = box(2) + face(2);

            rectangle( ...
                'Position',box, ...
                'EdgeColor','r', ...
                'LineWidth',2);

        end

    end

    hold off;

    title('Face / Eye / Mouth Detection');

    drawnow;

    key = get(gcf,'CurrentCharacter');

    if key == 'q'
        break;
    end

end

clear cam;
close all;