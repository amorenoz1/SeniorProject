#include "SRSEventBuilder.h"

ClassImp(SRSEventBuilder);

//============================================================================================

SRSEventBuilder::SRSEventBuilder(Int_t evtNb,  TString clustMaxMult, TString clustMaxSize, TString clustMinSize, TString clustMaxADCs,  TString padClustMaxMult, TString padClustMaxSize, TString padClustMinSize, TString padClustMaxADCs,  TString runType){ 
  // printf("==SRSEventBuilder::SRSEventBuilder() \n");

  fEventNo = evtNb;
  fEventCtr = -1;
  fPlaneSize = 102.4;

  fReadoutBoard = "CARTESIAN";
  fDetectorType = "STANDARD";
  fDetector  = "NOGEM";
  fPlane    = "NOGEMX";

  fPlaneSize          = 102.4;
  fTrapezoidLength    = 906.0; 
  fTrapezoidInRadius  = 220.0;
  fTrapezoidOutRadius = 430.0;

  fIsCrossTalkRemoved    = kTRUE;
  fCrossTalkMaxClustSize = 3;

  fSignalPeakMinTimeBin = 0;
  fSignalPeakMaxTimeBin = 9;

  fNbOfPadX = 10;
  fNbOfPadY = 10;

  fPadSizeX = 10.0;
  fPadSizeY = 10.0;

  fDetSizeX = 100.0;
  fDetSizeY = 100.0;

  fNbOfAPVs = 6;

  fIsGoodEvent = kFALSE;
  fIsGoodCluster = kFALSE;
  fIsGoodClusterEvent = kFALSE;
  fIsGoodEventInDetector = kFALSE;

  fClustMinSize = clustMinSize.Atoi();
  fClustMaxSize = clustMaxSize.Atoi();
  fClustMinADCs = clustMaxADCs.Atoi();
  fClustMaxMult = clustMaxMult.Atoi();

  fPadClustMinSize = padClustMinSize.Atoi();
  fPadClustMaxSize = padClustMaxSize.Atoi();
  fPadClustMinADCs = padClustMaxADCs.Atoi();
  fPadClustMaxMult = padClustMaxMult.Atoi();

  fIsHitMaxOrTotalADCs = "signalPeak";
  fClusterPositionCorrectionRootFile = "";

  fIsGoodEvent = kFALSE;
  fIsGoodCluster = kFALSE; 
  fIsGoodEventInDetector = kFALSE;

  fRunType = runType;
  fListOfHits = new TList;
  fListOfAPVEvents = new TList;
  fListOfHitsInPlane = new TList;

  fMapping = SRSMapping::GetInstance();

  map <Int_t, TString> listOfDetectors = fMapping->GetDetectorFromIDMap();
  map <Int_t, TString>::const_iterator det_itr;

  for (det_itr = listOfDetectors.begin(); det_itr != listOfDetectors.end(); det_itr++) {
    fDetector     = (* det_itr).second;
    fReadoutBoard =  fMapping->GetReadoutBoardFromDetector(fDetector);

    fTrapezoidLength    = fMapping->GetUVangleReadoutMap(fDetector) [0];
    fTrapezoidInRadius  = fMapping->GetUVangleReadoutMap(fDetector) [1];
    fTrapezoidOutRadius = fMapping->GetUVangleReadoutMap(fDetector) [2];

    if(fReadoutBoard == "PADPLANE") {
      fClustersInDetectorPlaneMap[fDetector] = new TList;
      fHitsInDetectorPlaneMap[fDetector] = new TList;
    }  

    else if (fReadoutBoard == "XYU_STRIPS") {
      list <TString> detectorPlaneListFromDetector =  fMapping->GetDetectorPlaneListFromDetector(fDetector);

      TString plane = detectorPlaneListFromDetector.front();
      fClustersInDetectorPlaneMap[plane] = new TList;
      fHitsInDetectorPlaneMap[plane]     = new TList;
      detectorPlaneListFromDetector.push_back(plane); 
      detectorPlaneListFromDetector.pop_front(); 
      //      printf("\n==SRSEventBuilder::SRSEventBuilder => Det=%s, readout=%s, plane=%s \n", fDetector.Data(), fReadoutBoard.Data(),plane.Data());

      plane = detectorPlaneListFromDetector.front();
      fClustersInDetectorPlaneMap[plane] = new TList;
      fHitsInDetectorPlaneMap[plane]     = new TList;
      detectorPlaneListFromDetector.push_back(plane); 
      detectorPlaneListFromDetector.pop_front(); 
      //      printf("==SRSEventBuilder::SRSEventBuilder => Det=%s, readout=%s, plane=%s \n", fDetector.Data(), fReadoutBoard.Data(),plane.Data());

      plane = detectorPlaneListFromDetector.front();
      fClustersInDetectorPlaneMap[plane] = new TList;
      fHitsInDetectorPlaneMap[plane]     = new TList;
      detectorPlaneListFromDetector.push_back(plane); 
      detectorPlaneListFromDetector.pop_front(); 
      //      printf("==SRSEventBuilder::SRSEventBuilder => Det=%s, readout=%s, plane=%s \n", fDetector.Data(), fReadoutBoard.Data(),plane.Data());
    }

    else {
      fClustersInDetectorPlaneMap[fMapping->GetDetectorPlaneListFromDetector(fDetector).front()] = new TList;
      fClustersInDetectorPlaneMap[fMapping->GetDetectorPlaneListFromDetector(fDetector).back()] = new TList;
      fHitsInDetectorPlaneMap[fMapping->GetDetectorPlaneListFromDetector(fDetector).front()] = new TList;
      fHitsInDetectorPlaneMap[fMapping->GetDetectorPlaneListFromDetector(fDetector).back()] = new TList;
      //      printf("==SRSEventBuilder::SRSEventBuilder => Det=%s, readout=%s, XPlane=%s, YPlane=%s\n", fDetector.Data(), fReadoutBoard.Data(), fMapping->GetDetectorPlaneListFromDetector(fDetector).front().Data(), fMapping->GetDetectorPlaneListFromDetector(fDetector).back().Data());
    }
  }
  listOfDetectors.clear();
  //  printf("==SRSEventBuilder::SRSEventBuilder ==> EXIT\n");

}

//============================================================================================
SRSEventBuilder::~SRSEventBuilder() {
  fTriggerList.clear();

  DeleteListOfHits(fListOfHits);
  DeleteListOfHits(fListOfHitsInPlane);
  DeleteListOfAPVEvents(fListOfAPVEvents);

  DeleteHitsInDetectorMap(fHitsInDetectorPlaneMap);
  DeleteClustersInDetectorMap(fClustersInDetectorPlaneMap);
}

//============================================================================================
template <typename M> void ClearVectorMap( M & amap ) {
  for ( typename M::iterator it = amap.begin(); it != amap.end(); ++it ) {
    ((*it).second).clear();
  }
  amap.clear();
}

//============================================================================================
void SRSEventBuilder::DeleteHitsInDetectorMap( map<TString, TList * > & stringListMap) {
  map < TString, TList* >::const_iterator itr;
  for (itr = stringListMap.begin(); itr != stringListMap.end(); itr++) {
    TList * listOfHits = (*itr).second;
    TIter nextHit(listOfHits);
    while( SRSHit * hit = ( (SRSHit *) nextHit() ) ) delete hit;
    listOfHits->Clear();
  }
  stringListMap.clear();
}

//============================================================================================
void SRSEventBuilder::DeleteClustersInDetectorMap( map<TString, TList * > & stringListMap) {
  map < TString, TList* >::const_iterator itr;
  for (itr = stringListMap.begin(); itr != stringListMap.end(); itr++) {
    TList * listOfClusters = (*itr).second;
    TIter nextCluster(listOfClusters);
    while( SRSCluster * cluster = ( (SRSCluster *) nextCluster() ) ) delete cluster;
    listOfClusters->Clear();
  }
  stringListMap.clear();
}

//============================================================================================
void SRSEventBuilder::DeleteListOfAPVEvents(TList * listOfAPVEvents) {
  TIter nextAPVEvent(listOfAPVEvents);
  while( SRSAPVEvent * apvEvent = ( (SRSAPVEvent *) nextAPVEvent() ) ) delete apvEvent;
  listOfAPVEvents->Clear();
  delete listOfAPVEvents;
}

//============================================================================================
void SRSEventBuilder::DeleteListOfClusters(TList * listOfClusters) {
  TIter nextCluster(listOfClusters);
  while(SRSCluster  * cluster = ( (SRSCluster *) nextCluster() ) ) delete cluster;
  listOfClusters->Clear();
  delete listOfClusters;
}

//============================================================================================
void SRSEventBuilder::DeleteListOfHits(TList * listOfHits) { 
  TIter nextHit(listOfHits);
  while( SRSHit * hit = ( (SRSHit *) nextHit() ) ) delete hit;
  listOfHits->Clear();
  delete listOfHits;
}

//============================================================================================
static Bool_t CompareClusterADCs( TObject *obj1, TObject *obj2) {
  Bool_t compare;
  if ( ( (SRSCluster*) obj1 )->GetClusterSumADCs() > ( ( SRSCluster*) obj2 )->GetClusterSumADCs()) compare = kTRUE;
  else compare = kFALSE;
  return compare;
}  

//===========================================================================================
void SRSEventBuilder::AddHitInDetectorPlane(SRSHit* hit) {
  fHitsInDetectorPlaneMap[hit->GetPlane()]->Add(hit);
  //printf("==SRSEventBuilder::AddHitInDetectorPlane() => plane = %s, strip=%d, adc=%f\n", hit->GetPlane().Data(),  hit->GetStripNo(), hit->GetHitADCs());
}

//============================================================================================
void SRSEventBuilder::ComputeClusters() {
  //  printf("==SRSEventBuilder::ComputeClusters() => Enter: nb of detector planes = %d\n",  fHitsInDetectorPlaneMap.size());
  map<TString, TList * >::const_iterator  listOfHits_itr;
  for (listOfHits_itr = fHitsInDetectorPlaneMap.begin(); listOfHits_itr != fHitsInDetectorPlaneMap.end(); ++listOfHits_itr) {

    fPlane             = (*listOfHits_itr).first;
    fListOfHitsInPlane = (*listOfHits_itr).second;

    if (fListOfHitsInPlane->GetSize() == 0 ) continue;
    fListOfHitsInPlane->Sort();

    fDetector     = fMapping->GetDetectorFromPlane(fPlane);
    fReadoutBoard = fMapping->GetReadoutBoardFromDetector(fDetector);
    fNbOfAPVs     = fMapping->GetNbOfAPVs(fPlane);
    fPlaneSize    = fMapping->GetSizeOfPlane(fPlane);

    Int_t clustMaxSize = fClustMaxSize;
    Int_t clustMinSize = fClustMinSize;
    Int_t clustMinADCs = fClustMinADCs;
   
    if (fDetector.Contains("GEMTRK"))  {
      clustMinSize = 3;
      clustMaxSize = 10;
      clustMinADCs = 100;
    }
   
    /**
    if (fDetector.Contains("GEMLCP"))  {
      clustMinSize = 2;
      clustMaxSize = 10;
      clustMinADCs = 50; 
    }
    if (fDetector.Contains("URWELLSTD") || fDetector.Contains("URWELLCHX"))  {
      clustMinSize = 2;
      clustMaxSize = 10;
      clustMinADCs = 40;
    }
       
    if ( fDetector.Contains("TG") )  {
      clustMinSize = 2;
      clustMaxSize = 10;
      clustMinADCs = 40; 
    }
    */

    if ( fReadoutBoard == "PADPLANE") {
      fPadSizeX     = fMapping->GetPadDetectorMap(fDetector) [0];
      fPadSizeY     = fMapping->GetPadDetectorMap(fDetector) [1];
      fNbOfPadX     = (Int_t) fMapping->GetPadDetectorMap(fDetector) [2];
      fNbOfPadY     = (Int_t) fMapping->GetPadDetectorMap(fDetector) [3];
      fNbOfAPVs     = (Int_t) fMapping->GetPadDetectorMap(fDetector) [4];
    }

    map<Int_t, SRSCluster *> clustersMap;
    if ( fReadoutBoard != "PADPLANE") {
      Int_t previousStrip = -2;
      Int_t clusterNo = -1;
      TIter nextHit(fListOfHitsInPlane);

      while( SRSHit * hit = ( (SRSHit *) nextHit() ) ) {
	Int_t currentStrip = hit->GetStripNo();
	Int_t apvIndexOnPlane = hit->GetAPVIndexOnPlane();
	Float_t hitADC = hit->GetHitADCs();
	if(currentStrip != (previousStrip + 1)) {
	  clusterNo++;
	}

	if(!clustersMap[clusterNo]) {
	  clustersMap[clusterNo] = new SRSCluster(clustMinSize, clustMaxSize, clustMinADCs, fPadClustMinSize, fPadClustMaxSize, fPadClustMinADCs);
	}
	clustersMap[clusterNo]->AddHitToCluster(hit);
	previousStrip = currentStrip;
      }
    }

    else { // IF PAD PLANE
     clustersMap[0] = PadReadoutCluster();
      //      printf("==SRSEventBuilder::ComputeClusters() => cluster size %d \n", PadReadoutCluster()->GetClusterSize());
   }

    //==========================================================================================
    map<Int_t, SRSCluster *>::const_iterator  cluster_itr;
    for (cluster_itr = clustersMap.begin(); cluster_itr != clustersMap.end(); cluster_itr++) {
      fIsGoodCluster = kTRUE;
      Int_t clusterId      = ( * cluster_itr ).first;
      SRSCluster * cluster = ( * cluster_itr ).second;
      cluster->SetPlane(fPlane);
      cluster->SetDetector(fDetector);
      cluster->SetDetectorType(fDetectorType);
      cluster->SetPlaneSize(fPlaneSize);
      cluster->SetNbOfHitsInCluster();
      cluster->SetNbOfAPVsOnPlane(fNbOfAPVs);
      cluster->SetReadoutBoard(fReadoutBoard);
      cluster->SetTrapezoidDetRadius(fTrapezoidInRadius, fTrapezoidOutRadius);
      cluster->SetPadReadoutParameters(fNbOfPadX, fNbOfPadY, fPadSizeX, fPadSizeY);
      cluster->ComputeClusterPosition();

      if ( cluster->IsClusterADCsTooSmall() ||  cluster->IsClusterSizeTooSmall() || cluster->IsClusterSizeTooBig()) {
	fIsGoodCluster = kFALSE;
	delete cluster;
	continue;
      }
      fClustersInDetectorPlaneMap[fPlane]->Add(cluster);
    }

    fClustersInDetectorPlaneMap[fPlane]->Sort(CompareClusterADCs);
    clustersMap.clear();     
  }
  fHitsInDetectorPlaneMap.clear();
  //  printf("==SRSEventBuilder::ComputeClusters()  Exit: \n");
}

//============================================================================================
SRSCluster * SRSEventBuilder::PadReadoutCluster() {
  vector < Int_t > clusterfinding; 

  // Pads with highest ADC value
  SRSHit * hitWithHighestADC = ((SRSHit *) (fListOfHitsInPlane->At(0)));
  Int_t padWithHighestADC = hitWithHighestADC->GetStripNo();

  Int_t padXNo = ((Int_t) padWithHighestADC / 8);
  Float_t xPad =  (( ((Int_t) padXNo ) + 0.5)  *  fPadSizeX) - 0.5 * (fPadSizeX * fNbOfPadX);
  xPad *= -1;

  Int_t period1 =  (Int_t) fNbOfPadX / fNbOfAPVs;
  Int_t period2 =  ((Int_t) (2 * fNbOfPadX / fNbOfAPVs));
  
  // == create a new cluster of hits
  SRSCluster * cluster = new SRSCluster(fClustMinSize, fClustMaxSize, fClustMinADCs, fPadClustMinSize, fPadClustMaxSize, fPadClustMinADCs);

  cluster->AddHitToCluster(hitWithHighestADC); 

  if (fPadClustMaxSize == 9) {
    //    printf("==SRSEventBuilder::PadReadoutCluster() nb of pads = %d < 10 \n", fPadClustMaxSize);
    clusterfinding.push_back(padWithHighestADC - 1); 
    clusterfinding.push_back(padWithHighestADC + 1); 
    clusterfinding.push_back(padWithHighestADC - period1);
    clusterfinding.push_back(padWithHighestADC + period1);

    clusterfinding.push_back(padWithHighestADC + period1 + 1);
    clusterfinding.push_back(padWithHighestADC + period1 - 1);
    clusterfinding.push_back(padWithHighestADC - period1 + 1);
    clusterfinding.push_back(padWithHighestADC - period1 - 1);
  }

  else if ( fPadClustMaxSize == 11) {
    //    printf("==SRSEventBuilder::PadReadoutCluster()  9 < nb of pads = %d < 12 \n", fPadClustMaxSize);
    clusterfinding.push_back(padWithHighestADC - 1); 
    clusterfinding.push_back(padWithHighestADC + 1); 
    clusterfinding.push_back(padWithHighestADC - period1);
    clusterfinding.push_back(padWithHighestADC + period1);

    clusterfinding.push_back(padWithHighestADC + period1 + 1);
    clusterfinding.push_back(padWithHighestADC + period1 - 1);
    clusterfinding.push_back(padWithHighestADC - period1 + 1);
    clusterfinding.push_back(padWithHighestADC - period1 - 1);

    clusterfinding.push_back(padWithHighestADC - period2);
    clusterfinding.push_back(padWithHighestADC + period2);
  }

  else if ( fPadClustMaxSize == 13) {
    //    printf("==SRSEventBuilder::PadReadoutCluster()  11 < nb of pads = %d < 14 \n", fPadClustMaxSize);
    clusterfinding.push_back(padWithHighestADC - 1); 
    clusterfinding.push_back(padWithHighestADC + 1); 
    clusterfinding.push_back(padWithHighestADC - period1);
    clusterfinding.push_back(padWithHighestADC + period1);

    clusterfinding.push_back(padWithHighestADC + period1 + 1);
    clusterfinding.push_back(padWithHighestADC + period1 - 1);
    clusterfinding.push_back(padWithHighestADC - period1 + 1);
    clusterfinding.push_back(padWithHighestADC - period1 - 1);

    clusterfinding.push_back(padWithHighestADC - period2);
    clusterfinding.push_back(padWithHighestADC + period2);

    clusterfinding.push_back(padWithHighestADC - 2); 
    clusterfinding.push_back(padWithHighestADC + 2); 
  }

  else if ( fPadClustMaxSize == 15) {
    //    printf("==SRSEventBuilder::PadReadoutCluster()  13 < nb of pads = %d < 16 \n", fPadClustMaxSize);
    clusterfinding.push_back(padWithHighestADC - 1); 
    clusterfinding.push_back(padWithHighestADC + 1); 
    clusterfinding.push_back(padWithHighestADC - period1);
    clusterfinding.push_back(padWithHighestADC + period1);

    clusterfinding.push_back(padWithHighestADC + period1 + 1);
    clusterfinding.push_back(padWithHighestADC + period1 - 1);
    clusterfinding.push_back(padWithHighestADC - period1 + 1);
    clusterfinding.push_back(padWithHighestADC - period1 - 1);

    clusterfinding.push_back(padWithHighestADC - period2);
    clusterfinding.push_back(padWithHighestADC + period2);

    clusterfinding.push_back(padWithHighestADC + period2 + 1);
    clusterfinding.push_back(padWithHighestADC + period2 - 1);
    clusterfinding.push_back(padWithHighestADC - period2 + 1);
    clusterfinding.push_back(padWithHighestADC - period2 - 1);
  }

  else if ( fPadClustMaxSize == 17) {
    //    printf("==SRSEventBuilder::PadReadoutCluster()  13 < nb of pads = %d < 18 \n", fPadClustMaxSize);
    clusterfinding.push_back(padWithHighestADC - 1); 
    clusterfinding.push_back(padWithHighestADC + 1); 
    clusterfinding.push_back(padWithHighestADC - period1);
    clusterfinding.push_back(padWithHighestADC + period1);

    clusterfinding.push_back(padWithHighestADC + period1 + 1);
    clusterfinding.push_back(padWithHighestADC + period1 - 1);
    clusterfinding.push_back(padWithHighestADC - period1 + 1);
    clusterfinding.push_back(padWithHighestADC - period1 - 1);

    clusterfinding.push_back(padWithHighestADC - 2); 
    clusterfinding.push_back(padWithHighestADC + 2); 
    clusterfinding.push_back(padWithHighestADC - period2);
    clusterfinding.push_back(padWithHighestADC + period2);

    clusterfinding.push_back(padWithHighestADC + period1 + 2);
    clusterfinding.push_back(padWithHighestADC + period1 - 2);
    clusterfinding.push_back(padWithHighestADC - period1 + 2);
    clusterfinding.push_back(padWithHighestADC - period1 - 2);
  }

  else if ( fPadClustMaxSize == 21) {
    //    printf("==SRSEventBuilder::PadReadoutCluster()  17 < nb of pads = %d < 22 \n", fPadClustMaxSize);
    clusterfinding.push_back(padWithHighestADC - 1); 
    clusterfinding.push_back(padWithHighestADC + 1); 
    clusterfinding.push_back(padWithHighestADC - period1);
    clusterfinding.push_back(padWithHighestADC + period1);

    clusterfinding.push_back(padWithHighestADC + period1 + 1);
    clusterfinding.push_back(padWithHighestADC + period1 - 1);
    clusterfinding.push_back(padWithHighestADC - period1 + 1);
    clusterfinding.push_back(padWithHighestADC - period1 - 1);

    clusterfinding.push_back(padWithHighestADC - 2); 
    clusterfinding.push_back(padWithHighestADC + 2); 
    clusterfinding.push_back(padWithHighestADC - period2);
    clusterfinding.push_back(padWithHighestADC + period2);

    clusterfinding.push_back(padWithHighestADC + period1 + 2);
    clusterfinding.push_back(padWithHighestADC + period1 - 2);
    clusterfinding.push_back(padWithHighestADC - period1 + 2);
    clusterfinding.push_back(padWithHighestADC - period1 - 2);

    clusterfinding.push_back(padWithHighestADC + period2 + 1);
    clusterfinding.push_back(padWithHighestADC + period2 - 1);
    clusterfinding.push_back(padWithHighestADC - period2 + 1);
    clusterfinding.push_back(padWithHighestADC - period2 - 1);
  }

  else {
    //    printf("==SRSEventBuilder::PadReadoutCluster() nb of pads = %d > 22 \n", fPadClustMaxSize);
    clusterfinding.push_back(padWithHighestADC - 1); 
    clusterfinding.push_back(padWithHighestADC + 1); 
    clusterfinding.push_back(padWithHighestADC - period1);
    clusterfinding.push_back(padWithHighestADC + period1);

    clusterfinding.push_back(padWithHighestADC + period1 + 1);
    clusterfinding.push_back(padWithHighestADC + period1 - 1);
    clusterfinding.push_back(padWithHighestADC - period1 + 1);
    clusterfinding.push_back(padWithHighestADC - period1 - 1);

    clusterfinding.push_back(padWithHighestADC - 2); 
    clusterfinding.push_back(padWithHighestADC + 2); 
    clusterfinding.push_back(padWithHighestADC - period2);
    clusterfinding.push_back(padWithHighestADC + period2);

    clusterfinding.push_back(padWithHighestADC + period1 + 2);
    clusterfinding.push_back(padWithHighestADC + period1 - 2);
    clusterfinding.push_back(padWithHighestADC - period1 + 2);
    clusterfinding.push_back(padWithHighestADC - period1 - 2);

    clusterfinding.push_back(padWithHighestADC + period2 + 1);
    clusterfinding.push_back(padWithHighestADC + period2 - 1);
    clusterfinding.push_back(padWithHighestADC - period2 + 1);
    clusterfinding.push_back(padWithHighestADC - period2 - 1);

    clusterfinding.push_back(padWithHighestADC - period2 - 2);
    clusterfinding.push_back(padWithHighestADC - period2 + 2);
    clusterfinding.push_back(padWithHighestADC + period2 - 2);
    clusterfinding.push_back(padWithHighestADC + period2 + 2);
  }

  Int_t n_hits = 1;
  for (Int_t hitNo = 0; hitNo < fListOfHitsInPlane->GetSize(); hitNo++) {
    SRSHit * neighborHit = ((SRSHit *) (fListOfHitsInPlane->At(hitNo)));
    if ( find(clusterfinding.begin(), clusterfinding.end(), neighborHit->GetStripNo()) != clusterfinding.end() ) {
      cluster->AddHitToCluster(neighborHit);
      n_hits++;
      //      printf("==SRSEventBuilder::PadReaddoutCluster() => hitNb = %d padNo = %d \n",  n_hits, neighborHit->GetStripNo());
    }
  }
  clusterfinding.clear();
  return cluster;
}

//============================================================================================
void SRSEventBuilder::CrossTalkFlag( TList *  listOfClusters ) {
  if(!fIsCrossTalkRemoved) return;
  Int_t nbOfClusters = listOfClusters->GetSize();
  if(nbOfClusters <2) return;
  TString readoutBoard = ((SRSCluster *) (listOfClusters->At(0)))->GetReadoutBoard();
  
  if( readoutBoard != "PADPLANE") {
    Float_t firstClusterADCs =  ((SRSCluster *) (listOfClusters->At(0)))->GetClusterSumADCs();
    Float_t firstClusterPosition = ((SRSCluster *) (listOfClusters->At(0)))->GetClusterPosition();

    for (Int_t k = 1; k < nbOfClusters; k++) {
      Float_t nextClusterADCs     = ((SRSCluster *) (listOfClusters->At(k)))->GetClusterSumADCs();
      Int_t nextClusterSize       = ((SRSCluster *) (listOfClusters->At(k)))->GetClusterSize();
      Float_t nextClusterPosition = ((SRSCluster *) (listOfClusters->At(k)))->GetClusterPosition();
      Float_t stripGap =  fabs(nextClusterPosition - firstClusterPosition) / 0.4;
      Float_t adcRatio =  firstClusterADCs / nextClusterADCs; 

      if ( ((stripGap > 30) && (stripGap < 34)) && (nextClusterSize <= fCrossTalkMaxClustSize) && (adcRatio > fClustMinADCs) ) ((SRSCluster *) (listOfClusters->At(k)))->SetCrossTalkFlag(kTRUE);
      else if ( ((stripGap > 54) && (stripGap < 58)) && (nextClusterSize <= fCrossTalkMaxClustSize) && (nextClusterADCs < fClustMinADCs) ) ((SRSCluster *) (listOfClusters->At(k)))->SetCrossTalkFlag(kTRUE);
      else if ( ((stripGap > 62) && (stripGap < 66)) && (nextClusterSize <= fCrossTalkMaxClustSize) && (nextClusterADCs < fClustMinADCs) ) ((SRSCluster *) (listOfClusters->At(k)))->SetCrossTalkFlag(kTRUE);
      else if ( ((stripGap > 86) && (stripGap < 90)) && (nextClusterSize <= fCrossTalkMaxClustSize) && (nextClusterADCs < fClustMinADCs) ) ((SRSCluster *) (listOfClusters->At(k)))->SetCrossTalkFlag(kTRUE);
      else ((SRSCluster *) (listOfClusters->At(1)))->SetCrossTalkFlag(kFALSE);
    }
  }
  else {
    Int_t lastClusterIndex = nbOfClusters - 1; 
    Int_t clusterSize = ((SRSCluster *) (listOfClusters->At(lastClusterIndex)))->GetClusterSize();
    Float_t padGap = fabs( ((SRSCluster *) (listOfClusters->At(0)))->GetCentralPadNo() - ((SRSCluster *) (listOfClusters->At(lastClusterIndex)))->GetCentralPadNo() );
    Float_t adcRatio  = ((SRSCluster *) (listOfClusters->At(0)))->GetClusterSumADCs() / ((SRSCluster *) (listOfClusters->At(lastClusterIndex)))->GetClusterSumADCs();
    if  ( (clusterSize < fCrossTalkMaxClustSize) && (lastClusterIndex < fPadClustMinADCs))  ((SRSCluster *) (listOfClusters->At(lastClusterIndex)))->SetCrossTalkFlag(kTRUE);  
    else ((SRSCluster *) (listOfClusters->At(lastClusterIndex)))->SetCrossTalkFlag(kFALSE);      
  }
}

//============================================================================================
Bool_t  SRSEventBuilder::IsAGoodEventInDetector(TString detector) {
  //  SRSMapping * mapping = SRSMapping::GetInstance();
  TString readoutBoard = fMapping->GetReadoutBoardFromDetector(detector);
  //printf("==SRSEventBuilder::IsAGoodEventInDetector() => detector=%s \n",detector.Data());

  Int_t maxClustMultiplicity = fClustMaxMult;
  if (readoutBoard == "PADPLANE")  maxClustMultiplicity = fPadClustMaxMult;

  if ( readoutBoard == "1DSTRIPS") {
    TString plane = (fMapping->GetDetectorPlaneListFromDetector(detector)).front();
    Int_t clustMultiplicity = fClustersInDetectorPlaneMap[plane]->GetSize();
    if ( (clustMultiplicity == 0) || (clustMultiplicity > fClustMaxMult) ) {
      fClustersInDetectorPlaneMap[plane]->Clear();
      fIsGoodEventInDetector = kFALSE;
    }
    else {
      fIsGoodEventInDetector = kTRUE;
    }
  }
  else if (readoutBoard == "PADPLANE") {
    Int_t clustMultiplicity = fClustersInDetectorPlaneMap[detector.Data()]->GetSize();
    if ( (clustMultiplicity == 0) || (clustMultiplicity > fPadClustMaxMult) ) {
      fClustersInDetectorPlaneMap[detector]->Clear();
      fIsGoodEventInDetector = kFALSE;
    }
    else {
      fIsGoodEventInDetector = kTRUE;
    }
  }

  else if (readoutBoard == "XYU_STRIPS")  {
    list <TString> detectorPlaneListFromDetector =  fMapping->GetDetectorPlaneListFromDetector(detector);;

    TString detPlaneX    = detectorPlaneListFromDetector.front();
    Int_t planeOrientX   = fMapping->GetPlaneOrientation(detPlaneX);
    TList * clusterListX = fClustersInDetectorPlaneMap[detPlaneX.Data()];
    detectorPlaneListFromDetector.push_back(detPlaneX); 
    detectorPlaneListFromDetector.pop_front(); 

    TString detPlaneY    = detectorPlaneListFromDetector.front();
    Int_t planeOrientY   = fMapping->GetPlaneOrientation(detPlaneY);
    TList * clusterListY = fClustersInDetectorPlaneMap[detPlaneY.Data()];
    detectorPlaneListFromDetector.push_back(detPlaneY); 
    detectorPlaneListFromDetector.pop_front(); 

    TString detPlaneU    = detectorPlaneListFromDetector.front();
    Int_t planeOrientU   = fMapping->GetPlaneOrientation(detPlaneU);
    TList * clusterListU = fClustersInDetectorPlaneMap[detPlaneU.Data()];
    detectorPlaneListFromDetector.push_back(detPlaneU); 
    detectorPlaneListFromDetector.pop_front(); 

    Int_t clustMultiplicityX = fClustersInDetectorPlaneMap[detPlaneX]->GetSize();
    Int_t clustMultiplicityY = fClustersInDetectorPlaneMap[detPlaneY]->GetSize();
    Int_t clustMultiplicityU = fClustersInDetectorPlaneMap[detPlaneU]->GetSize();

    if ( (clustMultiplicityX < 1) || (clustMultiplicityX > maxClustMultiplicity) || (clustMultiplicityY < 1) || (clustMultiplicityY > maxClustMultiplicity) || (clustMultiplicityU < 1) || (clustMultiplicityU > maxClustMultiplicity) ) {
      fIsGoodEventInDetector = kFALSE;
      fClustersInDetectorPlaneMap[detPlaneX]->Clear();
      fClustersInDetectorPlaneMap[detPlaneY]->Clear();
      fClustersInDetectorPlaneMap[detPlaneU]->Clear();
    }   
    else {
      fIsGoodEventInDetector = kTRUE;
      //     printf("==SRSEventBuilder::IsAGoodEventInDetector() => LEAVE detector=%s \n",detector.Data());
    }  
  }
  else {
    TString detPlaneX = (fMapping->GetDetectorPlaneListFromDetector(detector)).front();
    TString detPlaneY = (fMapping->GetDetectorPlaneListFromDetector(detector)).back();

    Int_t clustMultiplicityX = fClustersInDetectorPlaneMap[detPlaneX]->GetSize();
    Int_t clustMultiplicityY = fClustersInDetectorPlaneMap[detPlaneY]->GetSize();

    if ( (clustMultiplicityX < 1) || (clustMultiplicityX > maxClustMultiplicity) || (clustMultiplicityY < 1) || (clustMultiplicityY > maxClustMultiplicity) ) {
      fIsGoodEventInDetector = kFALSE;
      fClustersInDetectorPlaneMap[detPlaneX]->Clear();
      fClustersInDetectorPlaneMap[detPlaneY]->Clear();
    }
    else {
      fIsGoodEventInDetector = kTRUE;
      //     printf("==SRSEventBuilder::IsAGoodEventInDetector() => LEAVE detector=%s \n",detector.Data());
    }
  }
  return fIsGoodEventInDetector;
}

/**
//###############################################################//
//  SPECIAL CASE HALLD 2021 DATA WITH NO DATA IN Y COORDINATE  //
//  20210920_uRWELL_amp_hvScan_noTrkInY                          // 
//============================================================================================
Bool_t  SRSEventBuilder::IsAGoodEventInDetector(TString detector) {
  //  printf("==SRSEventBuilder::IsAGoodEventInDetector() => detector=%s \n",detector.Data());
  SRSMapping * mapping = SRSMapping::GetInstance();
  TString readoutBoard = mapping->GetReadoutBoardFromDetector(detector);
  Int_t maxClustMultiplicity = fClustMaxMult;

  TString detPlaneX = (mapping->GetDetectorPlaneListFromDetector(detector)).front();
  TString detPlaneY = (mapping->GetDetectorPlaneListFromDetector(detector)).front();

  Int_t clustMultiplicityX = fClustersInDetectorPlaneMap[detPlaneX]->GetSize();
  Int_t clustMultiplicityY = fClustersInDetectorPlaneMap[detPlaneY]->GetSize();

  if ( (clustMultiplicityX < 1) || (clustMultiplicityX > maxClustMultiplicity) || (clustMultiplicityY < 1) || (clustMultiplicityY > maxClustMultiplicity) ) {
    fIsGoodEventInDetector = kFALSE;
    fClustersInDetectorPlaneMap[detPlaneX]->Clear();
    fClustersInDetectorPlaneMap[detPlaneY]->Clear();
  }
  else {
    fIsGoodEventInDetector = kTRUE;
    //     printf("==SRSEventBuilder::IsAGoodEventInDetector() => LEAVE detector=%s \n",detector.Data());
  }
  return fIsGoodEventInDetector;
}
*/

//============================================================================================
Bool_t  SRSEventBuilder::IsAGoodClusterEvent(TString plane) {
  //  printf("  SRSEventBuilder::IsAGoodClusterEvent() ==> ENTER \n");

  fIsGoodClusterEvent = kFALSE;
  SRSMapping * mapping = SRSMapping::GetInstance();
  TString detector     = mapping->GetDetectorFromPlane(plane);
  TString readoutBoard = mapping->GetReadoutBoardFromDetector(detector);
  Int_t clustMultiplicity = fClustersInDetectorPlaneMap[plane.Data()]->GetSize();
  Int_t clustMaxMult = fClustMaxMult;

  if(readoutBoard == "PADPLANE") clustMaxMult = fPadClustMaxMult;
  if ( (clustMultiplicity == 0) || (clustMultiplicity > clustMaxMult) ) {
    fClustersInDetectorPlaneMap[plane.Data()]->Clear();
    fIsGoodClusterEvent  = kFALSE;
  }
  else {
   fIsGoodClusterEvent = kTRUE;
   //  printf("  SRSEventBuilder::IsAGoodClusterEvent() ==> ExiT  clustMultiplicity[%s] = %d \n",detector.Data(), clustMultiplicity);
  }
  return  fIsGoodClusterEvent;
}

//============================================================================================
 void  SRSEventBuilder::SetTriggerList(map<TString, TString> triggerList)  {
   fTriggerList.clear();
   fTriggerList = triggerList;
   //   printf("==SRSEventBuilder::SetTriggerList() ==> Exit:  fTriggerList=%d\n", fTriggerList.size());
 }

//============================================================================================
void  SRSEventBuilder::SetDetPlaneRange(map<TString, Float_t> detPlaneRangeMin, map<TString, Float_t> detPlaneRangeMax) {
  fDetPlaneRangeMin.clear();
  fDetPlaneRangeMax.clear();
  fDetPlaneRangeMin = detPlaneRangeMin;
  fDetPlaneRangeMax = detPlaneRangeMax;
}

//============================================================================================
Bool_t  SRSEventBuilder::IsAGoodEvent() {
  //  printf("  SRSEventBuilder::IsAGoodEvent() ==> ENTER \n");
  Int_t nbOfDetectorsToBeTriggered = fTriggerList.size();
  ComputeClusters();

  Int_t nbOfTriggeredDetectors = 0;
  SRSMapping * mapping = SRSMapping::GetInstance();

  if (nbOfDetectorsToBeTriggered == 0) {
    fIsGoodEvent = kTRUE;
  }
  else {
    map<TString, TString>::const_iterator trigger_itr;
    for (trigger_itr = fTriggerList.begin(); trigger_itr != fTriggerList.end(); trigger_itr++) {
      TString detector = (*trigger_itr).first;
      if (!IsAGoodEventInDetector(detector) ) {
	continue;      
      }
      else nbOfTriggeredDetectors++;
    }
    if (nbOfTriggeredDetectors == nbOfDetectorsToBeTriggered) {
      fIsGoodEvent = kTRUE;
    }
    else fIsGoodEvent = kFALSE;
  }
  //  printf("  SRSEventBuilder::IsAGoodEvent() ==> EXIT \n");
  return fIsGoodEvent;
}

//============================================================================================
map < Int_t, vector <Float_t > > SRSEventBuilder::GetDetectorCluster(TString detector) {
  //  printf("  SRSEventBuilder::GetDetectorClusterForTracking() ==> Enter: detector=%s \n", detector.Data());
  TString readoutBoard = fMapping->GetReadoutBoardFromDetector(detector);
  map < Int_t, vector <Float_t > > detectorClustMap;

  // XPOS
  Float_t clusterPos1 = 10000.0;
  Float_t xpos        = clusterPos1;
  Float_t adcSum1     = 0.;
  Float_t adcPeak1    = 0.;
  Float_t timing1     = 10000.0; 
  Float_t clustSize1  = 10000.0; 
  // YPOS
  Float_t clusterPos2 = 10000.0;
  Float_t ypos        = clusterPos2;
  Float_t adcSum2     = 0.;
  Float_t adcPeak2    = 0.;
  Float_t timing2     = 10000.0;
  Float_t clustSize2  = 10000.0; 
  // UPOS
  Float_t clusterPos3 = 10000.0;
  Float_t upos        = clusterPos3;
  Float_t adcSum3     = 0;
  Float_t adcPeak3    = 0;
  Float_t timing3     = 10000.0;  
  Float_t clustSize3  = 10000.0; 

  if (readoutBoard == "PADPLANE") {
    TList * clusterList = fClustersInDetectorPlaneMap[detector.Data()];
    Int_t clustMultiplicity = clusterList->GetSize();
    if (clustMultiplicity > 0) {
      if ( fPadClustMaxMult < clustMultiplicity) clustMultiplicity = fPadClustMaxMult;
      clusterPos1   = ((SRSCluster *) clusterList->At(0))->GetPadClustPosX();
      clusterPos2   = ((SRSCluster *) clusterList->At(0))->GetPadClustPosY();
      xpos     =  clusterPos1;
      ypos     =  clusterPos2; 
      adcSum1  = ((SRSCluster *) clusterList->At(0))->GetClusterSumADCs(); 
      adcSum2  = ((SRSCluster *) clusterList->At(0))->GetClusterSumADCs();
      adcPeak1 = ((SRSCluster *) clusterList->At(0))->GetClusterPeakADCs(); 
      adcPeak2 = ((SRSCluster *) clusterList->At(0))->GetClusterPeakADCs();
      timing1  = ((SRSCluster *) clusterList->At(0))->GetClusterTimeBin();
      timing2  = ((SRSCluster *) clusterList->At(0))->GetClusterTimeBin();
    }

    detectorClustMap[0].clear();
    detectorClustMap[0].push_back(xpos);
    detectorClustMap[0].push_back(ypos);
    detectorClustMap[0].push_back(adcSum1);
    detectorClustMap[0].push_back(adcSum2);
    detectorClustMap[0].push_back(timing1);
    detectorClustMap[0].push_back(timing2);
    detectorClustMap[0].push_back(clusterPos1);
    detectorClustMap[0].push_back(clusterPos2);
    detectorClustMap[0].push_back(adcPeak1);
    detectorClustMap[0].push_back(adcPeak2);
  }

  else if (readoutBoard == "XYU_STRIPS")  {
    //    printf("  SRSEventBuilder::GetDetectorClusterForTracking() ==> Enter:  detector =%s \n", detector.Data()); 
    list <TString> detectorPlaneListFromDetector =  fMapping->GetDetectorPlaneListFromDetector(fDetector);
    Int_t size = detectorPlaneListFromDetector.size();
    if (size == 3) {
      TString detPlaneX    = detectorPlaneListFromDetector.front();
      Int_t planeOrientX   = fMapping->GetPlaneOrientation(detPlaneX);
      TList * clusterListX = fClustersInDetectorPlaneMap[detPlaneX.Data()];
      detectorPlaneListFromDetector.pop_front(); 
      detectorPlaneListFromDetector.push_back(detPlaneX); 

      TString detPlaneY    = detectorPlaneListFromDetector.front();
      Int_t planeOrientY   = fMapping->GetPlaneOrientation(detPlaneY);
      TList * clusterListY = fClustersInDetectorPlaneMap[detPlaneY.Data()];
      detectorPlaneListFromDetector.pop_front(); 
      detectorPlaneListFromDetector.push_back(detPlaneY); 

      TString detPlaneU    = detectorPlaneListFromDetector.front();
      Int_t planeOrientU   = fMapping->GetPlaneOrientation(detPlaneU);
      TList * clusterListU = fClustersInDetectorPlaneMap[detPlaneU.Data()];
      detectorPlaneListFromDetector.pop_front(); 
      detectorPlaneListFromDetector.push_back(detPlaneU); 
      
      Int_t clustMultiplicityX = clusterListX->GetSize();
      Int_t clustMultiplicityY = clusterListY->GetSize();
      Int_t clustMultiplicityU = clusterListU->GetSize();
  
      if ( (clustMultiplicityX > 0) && (clustMultiplicityX <= fClustMaxMult) ) {
	clusterPos1 = ((SRSCluster *) clusterListX->At(0))->GetClusterPosition();
	clusterPos1 = planeOrientX * clusterPos1;
	xpos        = clusterPos1;
	adcSum1     = ((SRSCluster *) clusterListX->At(0))->GetClusterSumADCs(); 
	adcPeak1    = ((SRSCluster *) clusterListX->At(0))->GetClusterPeakADCs(); 
	timing1     = ((SRSCluster *) clusterListX->At(0))->GetClusterTimeBin();
	clustSize1  = ((SRSCluster *) clusterListX->At(0))->GetClusterSize();
      }

      if ( (clustMultiplicityY > 0) && (clustMultiplicityY <= fClustMaxMult) ) {
	clusterPos2 = ((SRSCluster *) clusterListY->At(0))->GetClusterPosition();
	clusterPos2 = planeOrientY * clusterPos2;
	ypos        = clusterPos2;
	adcSum2     = ((SRSCluster *) clusterListY->At(0))->GetClusterSumADCs(); 
	adcPeak2    = ((SRSCluster *) clusterListY->At(0))->GetClusterPeakADCs(); 
	timing2     = ((SRSCluster *) clusterListY->At(0))->GetClusterTimeBin();
	clustSize2  = ((SRSCluster *) clusterListY->At(0))->GetClusterSize();
      }

      if ( (clustMultiplicityU > 0) && (clustMultiplicityU <= fClustMaxMult) ) {
	clusterPos3 = ((SRSCluster *) clusterListU->At(0))->GetClusterPosition();
	clusterPos3 = planeOrientU * clusterPos3;
	upos        = clusterPos3;
	adcSum3     = ((SRSCluster *) clusterListU->At(0))->GetClusterSumADCs(); 
	adcPeak3    = ((SRSCluster *) clusterListU->At(0))->GetClusterPeakADCs(); 
	timing3     = ((SRSCluster *) clusterListU->At(0))->GetClusterTimeBin();
	clustSize3  = ((SRSCluster *) clusterListU->At(0))->GetClusterSize();
      }
      /**
      printf("\n  SRSEventBuilder::GetDetectorClusterForTracking() ==> Enter:  %s ==> yPos[%s]=%f, yADC[%s]=%f, \n",  detector.Data(), detPlaneY.Data(), ypos, detPlaneX.Data(),clustSize1);
      printf("  SRSEventBuilder::GetDetectorClusterForTracking() ==> Enter:  %s ==> xPos[%s]=%f, xADC[%s]=%f, \n",  detector.Data(), detPlaneX.Data(), xpos, detPlaneX.Data(),clustSize2);
      printf("  SRSEventBuilder::GetDetectorClusterForTracking() ==> Enter:  %s ==> uPos[%s]=%f, uADC[%s]=%f, \n",  detector.Data(), detPlaneU.Data(), upos, detPlaneU.Data(),clustSize3);  
      */    
    }
    detectorClustMap[0].clear();
    detectorClustMap[0].push_back(xpos);
    detectorClustMap[0].push_back(ypos);
    detectorClustMap[0].push_back(upos);
    detectorClustMap[0].push_back(adcSum1);
    detectorClustMap[0].push_back(adcSum2);
    detectorClustMap[0].push_back(adcSum3);
    detectorClustMap[0].push_back(timing1);
    detectorClustMap[0].push_back(timing2);
    detectorClustMap[0].push_back(timing3);
    detectorClustMap[0].push_back(clusterPos1);
    detectorClustMap[0].push_back(clusterPos2);
    detectorClustMap[0].push_back(clusterPos3);
    detectorClustMap[0].push_back(adcPeak1);
    detectorClustMap[0].push_back(adcPeak2);
    detectorClustMap[0].push_back(adcPeak3);
    detectorClustMap[0].push_back(clustSize1);
    detectorClustMap[0].push_back(clustSize2);
    detectorClustMap[0].push_back(clustSize3);
  }

  else {
    //    printf("  SRSEventBuilder::GetDetectorClusterForTracking() ==> Enter:  detector =%s \n", detector.Data()); 
    TString detPlaneX = (fMapping->GetDetectorPlaneListFromDetector(detector)).front();
    TString detPlaneY = (fMapping->GetDetectorPlaneListFromDetector(detector)).back();
    
    Int_t planeOrientX = fMapping->GetPlaneOrientation(detPlaneX);
    Int_t planeOrientY = fMapping->GetPlaneOrientation(detPlaneY);

    TList * clusterListX = fClustersInDetectorPlaneMap[detPlaneX.Data()];
    TList * clusterListY = fClustersInDetectorPlaneMap[detPlaneY.Data()];

    Int_t clustMultiplicityY = clusterListY->GetSize();
    Int_t clustMultiplicityX = clusterListX->GetSize();

    if ( ( clustMultiplicityX > 0) && ( clustMultiplicityX <= fClustMaxMult) ) {
      clusterPos1 = ((SRSCluster *) clusterListX->At(0))->GetClusterPosition();
      clusterPos1 = planeOrientX * clusterPos1;
      xpos        = clusterPos1;
      adcSum1     = ((SRSCluster *) clusterListX->At(0))->GetClusterSumADCs(); 
      adcPeak1    = ((SRSCluster *) clusterListX->At(0))->GetClusterPeakADCs(); 
      timing1     = ((SRSCluster *) clusterListX->At(0))->GetClusterTimeBin();
      clustSize1  = ((SRSCluster *) clusterListX->At(0))->GetClusterSize();
    }
    if ( (clustMultiplicityY > 0) && (clustMultiplicityY <= fClustMaxMult) ) {
      clusterPos2 = ((SRSCluster *) clusterListY->At(0))->GetClusterPosition();
      clusterPos2 = planeOrientY * clusterPos2;
      ypos        = clusterPos2;
      adcSum2     = ((SRSCluster *) clusterListY->At(0))->GetClusterSumADCs(); 
      adcPeak2    = ((SRSCluster *) clusterListY->At(0))->GetClusterPeakADCs(); 
      timing2     = ((SRSCluster *) clusterListY->At(0))->GetClusterTimeBin();
      clustSize1  = ((SRSCluster *) clusterListY->At(0))->GetClusterSize();
    }
    detectorClustMap[0].clear();
    detectorClustMap[0].push_back(xpos);
    detectorClustMap[0].push_back(ypos);
    detectorClustMap[0].push_back(adcSum1);
    detectorClustMap[0].push_back(adcSum2);
    detectorClustMap[0].push_back(timing1);
    detectorClustMap[0].push_back(timing2);
    detectorClustMap[0].push_back(clusterPos1);
    detectorClustMap[0].push_back(clusterPos2);
    detectorClustMap[0].push_back(adcPeak1);
    detectorClustMap[0].push_back(adcPeak2);
    detectorClustMap[0].push_back(clustSize1);
    detectorClustMap[0].push_back(clustSize2);
  }
  //  printf("  SRSEventBuilder::GetDetectorClusterForTracking() ==> Exit: \n");
  return detectorClustMap;  
}

/**
//###########################################################################################//
//    SPECIAL CASE HALLD 2021 DATA WITH NO DATA IN Y COORDINATE                              //
//    20210920_uRWELL_amp_hvScan_noTrkInY                                                    // 
//============================================================================================
map < Int_t, vector <Float_t > > SRSEventBuilder::GetDetectorCluster(TString detector) {
  //  printf("  SRSEventBuilder::GetDetectorCluster() ==> Enter: detector=%s \n", detector.Data());
  SRSMapping * mapping = SRSMapping::GetInstance();
  TString readoutBoard = mapping->GetReadoutBoardFromDetector(detector);
  map < Int_t, vector <Float_t > > detectorClustMap;

  TString detPlaneX = (mapping->GetDetectorPlaneListFromDetector(detector)).front();
  TString detPlaneY = (mapping->GetDetectorPlaneListFromDetector(detector)).front();

  Int_t planeOrientX = mapping->GetPlaneOrientation(detPlaneX);
  Int_t planeOrientY = mapping->GetPlaneOrientation(detPlaneY);

  TList * clusterListX = fClustersInDetectorPlaneMap[detPlaneX.Data()];
  TList * clusterListY = fClustersInDetectorPlaneMap[detPlaneY.Data()];

  Int_t clustMultiplicityX = clusterListX->GetSize();
  Int_t clustMultiplicityY = clusterListY->GetSize();
  Int_t clustMult = clustMultiplicityX;

  if ( clustMultiplicityY < clustMult ) clustMult = clustMultiplicityY;
  if ( fClustMaxMult < clustMult ) clustMult = fClustMaxMult;

  for (Int_t k = 0; k < clustMult; k++) {

    Float_t clusterPos1 = ((SRSCluster *) clusterListX->At(k))->GetClusterPosition();
    Float_t clusterPos2 = ((SRSCluster *) clusterListY->At(k))->GetClusterPosition();

    clusterPos1 = planeOrientX * clusterPos1;
    clusterPos2 = planeOrientY * clusterPos2;

    Float_t xpos =  clusterPos1;
    Float_t ypos =  clusterPos2;

    Float_t adcSum1 = ((SRSCluster *) clusterListX->At(k))->GetClusterSumADCs(); 
    Float_t adcSum2 = ((SRSCluster *) clusterListY->At(k))->GetClusterSumADCs();

    Float_t adcPeak1 = ((SRSCluster *) clusterListX->At(k))->GetClusterPeakADCs(); 
    Float_t adcPeak2 = ((SRSCluster *) clusterListY->At(k))->GetClusterPeakADCs();

    Float_t timing1 = ((SRSCluster *) clusterListX->At(k))->GetClusterTimeBin();
    Float_t timing2 = ((SRSCluster *) clusterListY->At(k))->GetClusterTimeBin();

    if ( (adcSum1 == 0) || (adcSum2 == 0) ) {
      fClustersInDetectorPlaneMap[detPlaneX.Data()]->Clear();
      fClustersInDetectorPlaneMap[detPlaneY.Data()]->Clear();
      continue;
    }    

    detectorClustMap[k].clear();
    detectorClustMap[k].push_back(xpos);
    detectorClustMap[k].push_back(ypos);
    detectorClustMap[k].push_back(adcSum1);
    detectorClustMap[k].push_back(adcSum2);
    detectorClustMap[k].push_back(timing1);
    detectorClustMap[k].push_back(timing2);
    detectorClustMap[k].push_back(clusterPos1);
    detectorClustMap[k].push_back(clusterPos2);
    detectorClustMap[k].push_back(adcPeak1);
    detectorClustMap[k].push_back(adcPeak2);
  }
  //  printf("  SRSEventBuilder::GetDetectorCluster() ==> Exit: \n");
  return detectorClustMap;  
}
*/
