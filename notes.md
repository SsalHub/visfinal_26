- 프로젝트 진행 과정
0. 준비단계: sam3 모델 접근 승인절차
1. 로컬에서 sam3 로드 
2. 데이터로 사용할 mp4 촬영
3. sam3에 영상과 프롬프트를 바탕으로 추론 수행
   1. 프롬프트를 'doll' 로 입력
      - 마스크가 검출되지 않음 (threshold=0.5)
   2. 프롬프트를 마찬가지로 입력하고 threshold를 0.15로 낮춤
      - 검출은 되었지만 신뢰도(score) 자체는 0.3 미만으로 검출
   3. 프롬프트를 'black doll'로 수정
      - 모든 프레임에서 마스크 검출된
   4. 프롬프트를 'black doll wearing a black sleep mask' 로 수정
      - 모든 프레임에서 마스크 검출되었으나, 안대 부분이 잘린 마스크 일부 검출됨
   5. 프롬프트를 'black plush toy'로 수정
      - 모든 프레임에서 마스크 검출됨, 이상이 발생한 마스크 없음
4. 데이터셋 v1 확정
   - clip 2, 3 추가 촬영 및 마스크 검출
5. 디퓨전 모델 선정
   - Stable Diffusion XL base 1.0
6. 디퓨전 모델 테스트
   1. 로컬에서 모델 로드
   2. 테스트로 학습 과정 없이 v1을 바탕으로 추론 수행
      - 키워드를 다르게 바꿔서 여러번 테스트 수행
        1. jalja plush toy
           - 15분 정도 소요
        2. plush toy
        3. black plush toy with big yellow eyes wearing a black sleep mask
7. 디퓨전 모델 학습



- 느낀 점
  - foundation 모델이나 diffusion 모델을 불러오고 학습시키는 것이 처음이라서 많이 어려움을 느꼈음
  - AI(claude)의 도움을 받아서 프로젝트 진행
  - 직접 작성하기 어려운 소스코드 작성이나 전체적인 프로젝트 과정 기획을 맡김
  - 우선 AI의 도움을 받아 진행 과정을 차근차근 이해하려고 노력함
    - foundation 모델의 로드 및 추론을 위한 프롬프트와 데이터 입력
    - 출력을 확인하고 결과의 품질을 검수
    - 