#include "SRSHit.h"
ClassImp(SRSHit);

//============================================================================================
SRSHit::SRSHit(Int_t apvId, Int_t index, Int_t nbAPVs, Int_t orient, TString det, TString readout, TString plane, TString detType, Int_t nbPadX, Int_t nbPadY, Int_t zeroSup, TString isMaxOrTotADCs,  Bool_t isHit,  Bool_t isActive, Int_t stripNo, Float_t adcs) {

  //  printf("SRSHit::SRSHit() \n") ;
  fTimeBinADCs.clear();

  fapvID   = apvId ;
  fHitADCs = 0 ;
  fStripNo = stripNo ;
  fPadNo   = stripNo ;
  fHitADCs = adcs ;

  fPadXNo   = 0 ;
  fPadYNo   = 0 ;
  fNbofPadX = nbPadX;
  fNbofPadY = nbPadY;

  fDetector     = det ;
  fPlane        = plane;
  fReadoutBoard = readout;
  fDetectorType = detType;

  fIsHitMaxOrTotalADCs = isMaxOrTotADCs ;

  fapvIndexOnPlane = index ;
  fNbAPVsOnPlane   = nbAPVs ;
  fAPVOrientation  = orient ;
  fSignalPeakBinNumber = 0 ;

  fIsHit = isHit ;
  fIsActiveChannel = isActive ;

  // if(fDetector.Contains("XYUGEM"))  printf("\n === SRSHit::SetStripNo(): => fDetector=%s, fReadoutBoard=%s, fPlane=%s,  fStripNo=%d, fNbAPVsOnPlane=%d, fAPVOrientation=%d\n", fDetector.Data(), fReadoutBoard.Data(), fPlane.Data(), fStripNo, fNbAPVsOnPlane, fAPVOrientation);

  SetStripNo(stripNo);
}

//============================================================================================
void SRSHit::Timing() {
  Bool_t timingStatus = kTRUE ;
  Int_t nBins = fTimeBinADCs.size() ;

  //  printf("\n === SRSHit::Timing() ==> nBins = %d\n", nBins);

  TH1F * timeBinHist = new TH1F("timeBinHist", "timeBinHist", nBins, 0, (nBins-1) ) ;
  for (Int_t k = 0; k < nBins; k++) { 
    timeBinHist->Fill(k,fTimeBinADCs[k]) ;
    //   printf("=== SRSHit::Timing() ==> plane =%s, timeSlide=%d,  ADC = %f\n", fPlane.Data(), k,fTimeBinADCs[k]);
  }
  fSignalPeakBinNumber = timeBinHist->GetMaximumBin() ; 
  // printf("=== SRSHit::Timing() ==> plane = %s,  Peak tim bin = %d\n", fPlane.Data(), fSignalPeakBinNumber);
  delete timeBinHist ;
}

//============================================================================================
void SRSHit::SetHitADCs(Float_t zeroSupCut, Float_t charges, TString isHitMaxOrTotalADCs) {
  fIsHitMaxOrTotalADCs = isHitMaxOrTotalADCs ;

  if(zeroSupCut > 0.0 ) {
    Float_t totalADCs = 0, minADCs = 0, maxADCs = 0 ;
    Int_t nBins = fTimeBinADCs.size() ;
    for (Int_t k = 0; k < nBins; k++) {
      totalADCs += fTimeBinADCs[k] ;
     if(fTimeBinADCs[k] > maxADCs) maxADCs = fTimeBinADCs[k] ;
    }
    totalADCs /= nBins ;
    if (fIsHitMaxOrTotalADCs == "signalPeak") fHitADCs = maxADCs ;
    else                                      fHitADCs = totalADCs ;
  }
  else {
    fHitADCs = charges ;
  }
}

//============================================================================================
void SRSHit::SetStripNo(Int_t stripNo) {
    if (fapvIndexOnPlane > fNbAPVsOnPlane ) return;

    fAbsoluteStripNo = stripNo;

    if ((fReadoutBoard == "UV_ANGLE_OLD") &&  (fDetectorType == "EICPROTO1") ) {
        Int_t apvIndexOnPlaneEICBOT =  0 ;
        if (fapvIndexOnPlane < 4 ) apvIndexOnPlaneEICBOT = fapvIndexOnPlane + 8 ;
        else                       apvIndexOnPlaneEICBOT = fapvIndexOnPlane - 4;

        if ((fAPVOrientation == 0) && ((fPlane.Contains("TOP"))  && (fapvIndexOnPlane > 3)) || ((fPlane.Contains("BOT"))  && ( apvIndexOnPlaneEICBOT < 8))) {
            stripNo = 63 - stripNo ;
        }

        if (fPlane.Contains("TOP")) fStripNo = stripNo + (64 * (fapvIndexOnPlane % fNbAPVsOnPlane)) ;
        else                        fStripNo = stripNo + (64 * (apvIndexOnPlaneEICBOT % fNbAPVsOnPlane)) ;
    } else if ( (fReadoutBoard == "1DSTRIPS") || (fReadoutBoard == "CARTESIAN") || (fReadoutBoard == "CMSGEM") || (fReadoutBoard == "UV_ANGLE")  ) {

        if(fDetector == "CylZigZag" ||fDetector == "CylStraight"){
            if (stripNo % 2 == 1) { stripNo = 64 - ((stripNo+1)/2); }
            else if (stripNo % 2 == 0) { stripNo = 64 + (stripNo/2); }
        }

        if(fAPVOrientation == 0) stripNo = 127 - stripNo ;

        fStripNo = stripNo + (NCH * ((fapvID - 16)%8)); 
    }
    else if  ( fReadoutBoard == "XYU_STRIPS")  {
        if(fAPVOrientation == 0) stripNo = 127 - stripNo ;
        if ( (fPlane == "XYUGEMU") && (fapvID == 31) ) stripNo = stripNo - 1;
        fStripNo = stripNo + (NCH * (fapvIndexOnPlane % fNbAPVsOnPlane)) ;
    }

    else if (fReadoutBoard == "SBS_UV_STRIPS") {
        if(fAPVOrientation == 0) stripNo = 127 - stripNo;
        fStripNo = stripNo + (NCH * (fapvIndexOnPlane % fNbAPVsOnPlane));
    }

    else if (fReadoutBoard == "PADPLANE.OLD") {
        if(fAPVOrientation == 0) stripNo = 127 - stripNo ;
        fStripNo = stripNo ;
        fPadNo   = stripNo;
        Int_t period =  (Int_t) fNbofPadX / fNbAPVsOnPlane ;
        fPadYNo = (fPadNo % period) + (period * fapvIndexOnPlane);
        fPadXNo = ((Int_t) fPadNo / period); 

        if(fDetector=="CAPA9MM") {
            if ( stripNo <= 7 ) {
                fPadNo  = stripNo;
                fPadXNo = stripNo + 2; 
                fPadYNo = 0; 
            }

            else if ( (stripNo >= 8) && (stripNo <= 15) ) {
                fPadNo  = stripNo;
                fPadXNo = stripNo - 6; 
                fPadYNo = 1; 
            }
            else if ( (stripNo >=16) && (stripNo <= 111) ) {
                fPadNo  = stripNo + 8;
                fPadXNo = (fPadNo % period) + (period * fapvIndexOnPlane);
                fPadYNo = ((Int_t) (fPadNo / period)); 
            }
            else if ( (stripNo >= 112) && (stripNo <= 119) ) {
                fPadNo  = stripNo;
                fPadXNo = stripNo - 110; 
                fPadYNo = 10; 
            }
            else {
                fPadNo  = stripNo;
                fPadXNo = stripNo - 118; 
                fPadYNo = 11; 
            }
        }
    }

    else if (fReadoutBoard == "PADPLANE") {
        if(fAPVOrientation == 0) stripNo = 127 - stripNo ;
        fStripNo = stripNo ;
        fPadNo   = stripNo;

        if ( (fapvIndexOnPlane == 0) || (fapvIndexOnPlane == 1) ){
            fPadYNo = (fPadNo % 16);
            fPadXNo = ((Int_t) fPadNo / 16) + (8 * (fapvIndexOnPlane % 2));
        }

        if ( (fapvIndexOnPlane == 2) || (fapvIndexOnPlane == 3) ){
            fPadXNo = (fPadNo % 16) + 16; 
            fPadYNo = ((Int_t) fPadNo / 16) + (8 * (fapvIndexOnPlane % 2));
        }

        if ( (fapvIndexOnPlane == 4) || (fapvIndexOnPlane == 5)) {
            fPadYNo = (fPadNo % 16)  + 16;
            fPadXNo = ((Int_t) fPadNo / 16) + (8 * (fapvIndexOnPlane % 2));
        }

        if ( (fapvIndexOnPlane == 6) || (fapvIndexOnPlane == 7)) {
            fPadXNo = (fPadNo % 16)  + 16;
            fPadYNo = ((Int_t) fPadNo / 16) + (8 * (fapvIndexOnPlane % 2)) + 16 ;
        }

    }

    else {
        if(fAPVOrientation == 0) stripNo = 127 - stripNo ;
        fStripNo = stripNo ;
    }
}

//====================================================================================================================
int SRSHit::Compare(const TObject *obj) const {
  int compare = 0;
  if (fReadoutBoard == "PADPLANE")  compare = (fHitADCs < ((SRSHit*)obj)->GetHitADCs()) ? 1 : -1;
  else                              compare = (fStripNo > ((SRSHit*)obj)->GetStripNo()) ? 1 : -1;
  return compare ;
}

//============================================================================================
SRSHit::~SRSHit(){
  fTimeBinADCs.clear() ;

